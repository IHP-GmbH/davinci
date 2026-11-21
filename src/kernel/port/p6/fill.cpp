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

#include "port/p6/fill.hpp"
#include "bridge/rings.hpp"
#include "bridge/box_grid.hpp"
#include "filtering/polygon_relation.hpp"
#include "machine/math.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <exception>
#include <limits>
#include <stdexcept>
#include <omp.h>
namespace davinci::port::p6 {
namespace {
using namespace Clipper2Lib;
std::atomic<uint64_t> calls{0};
// Whole-layer booleans fill computes for its fillable region (the exclude
// subtracted once), counted so a test can prove none is computed and dropped.
std::atomic<uint64_t> fillable_booleans{0};
// Existing interface refusal limits; unchanged by the native port.
constexpr int64_t candidate_budget=int64_t{1}<<23;
constexpr int64_t pass_budget=10000;
int64_t coordinate(__int128 v, int bits=64) {
    if (v<INT64_MIN || v>INT64_MAX || (bits==32 && (v<=INT32_MIN || v>INT32_MAX)))
        throw std::overflow_error("fill: a candidate corner leaves the run's coordinate width");
    return static_cast<int64_t>(v);
}
__int128 floor_div(__int128 a,__int128 b) { return a/b-(a<0 && a%b!=0); }
struct Frame { int64_t ax,ay,lx,ly,hx,hy; };
std::vector<Frame> frames(api::PolygonSet& room,const FillOptions& o,bool first) {
    std::vector<Frame> out;
    if (room.get_data().paths.empty()) return out;
    if (o.fixed) {
        auto b=room.bbox();
        if (first && o.initial_box) { b.min_x=o.bx0;b.min_y=o.by0;b.max_x=o.bx1;b.max_y=o.by1; }
        out.push_back({o.ox,o.oy,b.min_x,b.min_y,b.max_x,b.max_y});
        return out;
    }
    auto merged=bridge::merged_exact(room); const auto& d=merged->get_data();
    for (size_t k=0;k<d.paths.size();++k) {
        if (d.has_valid_topology() && d.owner_idx[k]!=static_cast<int32_t>(k)) continue;
        const auto& p=d.paths[k]; if (p.empty()) continue;
        Frame f{p[0].x,p[0].y,p[0].x,p[0].y,p[0].x,p[0].y};
        for (const auto& v:p) {
            if (v.y<f.ay || (v.y==f.ay && v.x<f.ax)) { f.ax=v.x; f.ay=v.y; }
            f.lx=std::min(f.lx,v.x); f.ly=std::min(f.ly,v.y);
            f.hx=std::max(f.hx,v.x); f.hy=std::max(f.hy,v.y);
        }
        out.push_back(f);
    }
    return out;
}
geometry::LayerPolygons boxes(const std::vector<std::pair<int64_t,int64_t>>& positions,
                             const FillOptions& o,bool grown) {
    geometry::LayerPolygons d; d.topology_valid=true;
    d.paths.resize(positions.size()); d.parent_idx.assign(positions.size(),-1);
    d.owner_idx.resize(positions.size());
    const int64_t mx=grown?o.mx:0,my=grown?o.my:0;
    // Validate outside the parallel region so exceptions cross the binding safely.
    for (const auto& p:positions) {
        coordinate((__int128)p.first+o.x0-mx,o.bits); coordinate((__int128)p.first+o.x1+mx,o.bits);
        coordinate((__int128)p.second+o.y0-my,o.bits); coordinate((__int128)p.second+o.y1+my,o.bits);
    }
#pragma omp parallel for schedule(static)
    for (int64_t k=0;k<static_cast<int64_t>(positions.size());++k) {
        const auto& p=positions[k];
        int64_t x=p.first+o.x0-mx,y=p.second+o.y0-my;
        int64_t r=p.first+o.x1+mx,t=p.second+o.y1+my;
        if (r<x) std::swap(r,x);
        if (t<y) std::swap(t,y);
        d.paths[k]={{x,y},{r,y},{r,t},{x,t}}; d.owner_idx[k]=k;
    }
    return d;
}
std::vector<std::pair<int64_t,int64_t>> positions(api::PolygonSet& room,const FillOptions& o,bool first) {
    std::vector<std::pair<int64_t,int64_t>> out;
    const __int128 det=(__int128)o.rx*o.cy-(__int128)o.ry*o.cx;
    __int128 total=0;
    for (const auto& f:frames(room,o,first)) {
        __int128 il=0,ih=0,jl=0,jh=0; bool first=true;
        for (auto x:{(__int128)f.lx-o.x1,(__int128)f.hx-o.x0})
            for (auto y:{(__int128)f.ly-o.y1,(__int128)f.hy-o.y0}) {
                __int128 i=(__int128)o.cy*(x-f.ax)-(__int128)o.cx*(y-f.ay);
                __int128 j=-(__int128)o.ry*(x-f.ax)+(__int128)o.rx*(y-f.ay);
                if (first) { il=ih=i; jl=jh=j; first=false; }
                else { il=std::min(il,i); ih=std::max(ih,i); jl=std::min(jl,j); jh=std::max(jh,j); }
            }
        il=floor_div(il,det)-1; ih=floor_div(ih,det)+2;
        jl=floor_div(jl,det)-1; jh=floor_div(jh,det)+2;
        total+=(ih-il+1)*(jh-jl+1);
        if (total>candidate_budget) throw std::overflow_error("fill would enumerate past the candidate budget");
        for (__int128 i=il;i<=ih;++i) for (__int128 j=jl;j<=jh;++j)
            out.emplace_back(coordinate((__int128)f.ax+i*o.rx+j*o.cx),
                             coordinate((__int128)f.ay+i*o.ry+j*o.cy));
    }
    std::sort(out.begin(),out.end()); out.erase(std::unique(out.begin(),out.end()),out.end());
    return out;
}
struct ClipRows {
    std::vector<bridge::GridBox> boxes;
    std::vector<uint8_t> sweepable;
};
ClipRows clip_rows(api::PolygonSet& rows) {
    const auto& d=rows.get_data();
    ClipRows out;
    std::vector<size_t> owner(d.paths.size());
    std::vector<size_t> vertices;
    for (size_t k=0;k<d.paths.size();++k) {
        if (d.has_valid_topology() && d.owner_idx[k]!=static_cast<int32_t>(k)) continue;
        owner[k]=out.boxes.size();
        out.boxes.push_back({INT64_MAX,INT64_MAX,INT64_MIN,INT64_MIN});
        out.sweepable.push_back(1);
        vertices.push_back(0);
    }
    for (size_t k=0;k<d.paths.size();++k) {
        const size_t row=owner[d.has_valid_topology()?d.owner_idx[k]:k];
        auto& b=out.boxes[row];
        const auto& p=d.paths[k];
        vertices[row]+=p.size();
        std::vector<std::array<int64_t,4>> sloped;
        for (size_t v=0;v<p.size();++v) {
            const auto& a=p[v]; const auto& next=p[(v+1)%p.size()];
            b.x0=std::min(b.x0,a.x); b.y0=std::min(b.y0,a.y);
            b.x1=std::max(b.x1,a.x); b.y1=std::max(b.y1,a.y);
            if (a.x!=next.x && a.y!=next.y) sloped.push_back({a.x,a.y,next.x,next.y});
        }
        // A keyhole's two opposite cut edges are not polygon boundaries.
        std::sort(sloped.begin(),sloped.end());
        for (const auto& e:sloped)
            if (!std::binary_search(sloped.begin(),sloped.end(),
                std::array<int64_t,4>{e[2],e[3],e[0],e[1]})) out.sweepable[row]=0;
        // The preserved deep clip's MAX_SWEEP_VERTICES admission limit.
        if (vertices[row]>256) out.sweepable[row]=0;
    }
    return out;
}
// Match the deep clip's scopes: only subjects that need winding arithmetic
// are joined through common, positive-area intruder-box pairs. Their merge
// precedes subtraction. In particular a circle and a triangle can acquire a
// rounded crossing here that a later merge with an untouched box must retain.
// Unreached rows and independent Manhattan subjects keep their original rows.
std::vector<std::vector<int64_t>> clip_groups(api::PolygonSet& rows,api::PolygonSet& intruders) {
    auto subjects=clip_rows(rows); auto clips=clip_rows(intruders);
    const size_t n=subjects.boxes.size(),m=clips.boxes.size();
    if (n+m>=UINT32_MAX) throw std::overflow_error("fill: too many clipping rows");
    std::unique_ptr<bridge::BoxGrid> grid;
    if (bridge::box_grid_fits(m)) grid=std::make_unique<bridge::BoxGrid>(clips.boxes);
    std::vector<std::vector<uint32_t>> reached(n);
#pragma omp parallel for schedule(static)
    for (int64_t i=0;i<static_cast<int64_t>(n);++i) {
        const auto& a=subjects.boxes[i];
        auto visit=[&](size_t j) {
            const auto& b=clips.boxes[j];
            if (a.x0<b.x1 && b.x0<a.x1 && a.y0<b.y1 && b.y0<a.y1)
                reached[i].push_back(j);
            return true;
        };
        if (grid) grid->for_each_meeting(a,visit);
        else for (size_t j=0;j<m;++j) visit(j);
    }
    std::vector<uint32_t> pairs;
    for (size_t i=0;i<n;++i) {
        bool bad=!subjects.sweepable[i];
        for (auto j:reached[i]) bad=bad || !clips.sweepable[j];
        if (bad) for (auto j:reached[i]) {
            pairs.push_back(i); pairs.push_back(n+j);
        }
    }
    std::vector<uint32_t> labels(n+m);
    std::string why;
    auto backend=machine::math::make_cpu_backend(omp_get_max_threads());
    if (!backend->connected_components(n+m,pairs.data(),pairs.size()/2,labels.data(),why))
        throw std::runtime_error("fill: clipping components: "+why);
    std::vector<std::vector<int64_t>> groups(n);
    for (size_t i=0;i<n;++i) groups[labels[i]].push_back(i);
    groups.erase(std::remove_if(groups.begin(),groups.end(),
        [](const auto& group) { return group.empty(); }),groups.end());
    return groups;
}
std::unique_ptr<api::PolygonSet> row_remainder(api::PolygonSet& rows,
    api::PolygonSet* exclude,api::PolygonSet& grown) {
    const auto& source=rows.get_data();
    auto groups=clip_groups(rows,grown);
    const bridge::PolygonRows subjects(rows), clips(grown, true);
    std::unique_ptr<bridge::PolygonRows> exclusions;
    if (exclude) exclusions = std::make_unique<bridge::PolygonRows>(*exclude, true);
    std::vector<std::unique_ptr<api::PolygonSet>> parts(groups.size());
    if (exclude) exclude->get_data();
    grown.get_data();
    std::vector<std::exception_ptr> failures(groups.size());
#pragma omp parallel for schedule(static)
    for (int64_t k=0;k<static_cast<int64_t>(groups.size());++k) {
        try {
            auto subject=subjects.select(groups[k].data(),groups[k].size());
            auto bounds=subjects.box(groups[k][0]);
            for (auto row:groups[k]) {
                const auto b=subjects.box(row);
                bounds.x0=std::min(bounds.x0,b.x0); bounds.y0=std::min(bounds.y0,b.y0);
                bounds.x1=std::max(bounds.x1,b.x1); bounds.y1=std::max(bounds.y1,b.y1);
            }
            if (groups[k].size()>1) subject=bridge::merged_exact(*subject);
            if (exclusions) {
                const auto near=exclusions->meeting(bounds);
                auto part=exclusions->select(near.data(),near.size());
                subject=bridge::boolean_exact(*subject,*part,2);
            }
            const auto near=clips.meeting(bounds);
            auto part=clips.select(near.data(),near.size());
            auto clipped=bridge::boolean_exact(*subject,*part,2);
            bridge::RingStream stream;
            bridge::rings_from_polygon_set(*clipped,stream);
            parts[k]=bridge::polygon_set_from_rings(source.layer_key,
                stream.x.data(),stream.y.data(),stream.sizes.data(),stream.sizes.size(),false);
        } catch (...) { failures[k]=std::current_exception(); }
    }
    for (const auto& failure:failures) if (failure) std::rethrow_exception(failure);
    geometry::LayerPolygons result; result.layer_key=source.layer_key;
    result.topology_valid=true;
    for (auto& part:parts) {
        const auto& d=part->get_data(); const int32_t base=result.paths.size();
        for (size_t k=0;k<d.paths.size();++k) {
            result.paths.push_back(d.paths[k]);
            result.parent_idx.push_back(d.parent_idx[k]<0?-1:d.parent_idx[k]+base);
            result.owner_idx.push_back(d.owner_idx[k]+base);
        }
    }
    return std::make_unique<api::PolygonSet>(std::move(result));
}
}
FillResult fill(api::PolygonSet& input,api::PolygonSet* exclude,const FillOptions& o,
                api::PolygonSet* remainder_rows) {
    ++calls;
    if (o.x1<=o.x0 || o.y1<=o.y0) throw std::invalid_argument("fill's footprint must have area");
    if (o.rx<=0 || o.cy<=0) throw std::invalid_argument("fill: positive x component and positive y component required");
    if ((__int128)o.rx*o.cy-(__int128)o.ry*o.cx<=0) throw std::invalid_argument("fill: positive cross product required");
    // THE FILLABLE REGION, `input - exclude`, computed once: for deep rows
    // (remainder_rows) by the per-group clip the deep boolean answers with,
    // otherwise by one whole-layer boolean -- 1.2.0's `self.not_(exclude)`
    // (python/davinci/_command_bodies/builders.py:1607-1608 at 7e98fa4d).
    // The whole-layer boolean was also computed for deep rows and then
    // replaced by the clip's answer.
    std::unique_ptr<api::PolygonSet> fillable;
    if (exclude && remainder_rows) {
        auto clipped=row_remainder(*remainder_rows,nullptr,*exclude);
        fillable=bridge::merged_exact(*clipped);
    } else if (exclude) {
        ++fillable_booleans;
        fillable=bridge::boolean_exact(input,*exclude,2);
    } else {
        fillable=bridge::merged_exact(input);
    }
    auto room=bridge::merged_exact(*fillable);
    std::vector<std::pair<int64_t,int64_t>> all;
    bool converged=false;
    for (int64_t pass=0;pass<pass_budget;++pass) {
        auto pos=positions(*room,o,pass==0); auto candidates=boxes(pos,o,false);
        // Adjacent footprints are independent subjects, as cands.raw().inside(room).
        candidates.merge_sticky_raw=true;
        auto kept=filtering::select_inside_by_polygon_relation(candidates,room->get_data());
        if (kept.paths.empty()) { converged=true; break; }
        std::vector<std::pair<int64_t,int64_t>> picked;
        for (const auto& p:kept.paths) {
            if (p.empty()) continue;
            int64_t x=p[0].x,y=p[0].y;
            for (const auto& v:p) { x=std::min(x,v.x); y=std::min(y,v.y); }
            picked.emplace_back(coordinate((__int128)x-o.x0),coordinate((__int128)y-o.y0));
        }
        all.insert(all.end(),picked.begin(),picked.end());
        if (!o.multi) { converged=true; break; }
        api::PolygonSet grown(boxes(picked,o,true)); room=bridge::boolean_exact(*room,grown,2);
    }
    if (!converged) throw std::overflow_error("fill: 10000 multi passes did not converge");
    FillResult result; result.placed=std::make_unique<api::PolygonSet>(boxes(all,o,false));
    if (o.left) {
        api::PolygonSet grown(boxes(all,o,true));
        result.remaining=(remainder_rows && !exclude)?row_remainder(*remainder_rows,nullptr,grown)
            :bridge::boolean_exact(*fillable,grown,2);
    }
    return result;
}
// {fill calls, whole-layer fillable booleans}; `reset` zeroes both.
std::vector<uint64_t> fill_stats(bool reset) {
    if (reset) return {calls.exchange(0), fillable_booleans.exchange(0)};
    return {calls.load(), fillable_booleans.load()};
}
}
