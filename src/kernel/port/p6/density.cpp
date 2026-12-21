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

#include "port/p6/density.hpp"
#include "bridge/rings.hpp"
#include "bridge/window_area.hpp"
#include "port/p6/density_routed.hpp"
#include "geometry/topology.hpp"
#include <algorithm>
#include <atomic>
#include <limits>
#include <stdexcept>
namespace davinci::port::p6 {
namespace {
std::atomic<uint64_t> scans{0};
std::atomic<uint64_t> straight_copies{0};
using namespace Clipper2Lib;
int64_t checked(__int128 v) {
    if (v < INT64_MIN || v > INT64_MAX) throw std::overflow_error("density integer overflow");
    return static_cast<int64_t>(v);
}
__int128 floor_div(__int128 a, __int128 b) {
    return a/b - (a<0 && a%b!=0);
}
int64_t half(__int128 a) { return checked(a>=0 ? (a+1)/2 : -((-a+1)/2)); }
__int128 area2(const Path64& p) {
    __int128 v=0;
    for (size_t k=0; k<p.size(); ++k) {
        const auto& a=p[k]; const auto& b=p[(k+1)%p.size()];
        v+=(__int128)a.x*b.y-(__int128)a.y*b.x;
    }
    return v<0 ? -v : v;
}
std::unique_ptr<api::PolygonSet> boxes(uint32_t key, Paths64 paths) {
    geometry::LayerPolygons d; d.layer_key=key; d.paths=std::move(paths);
    d.topology_valid=true;
    for (size_t i=0; i<d.paths.size(); ++i) {
        d.parent_idx.push_back(-1); d.owner_idx.push_back(i);
    }
    return std::make_unique<api::PolygonSet>(std::move(d));
}
Path64 box(int64_t x, int64_t y, int64_t w, int64_t h, int bits) {
    int64_t r=checked((__int128)x+w), t=checked((__int128)y+h);
    if (bits==32 && (std::min(x,y)<INT32_MIN || std::max(r,t)>INT32_MAX))
        throw std::overflow_error("density window leaves the run's coordinate width");
    return {{x,y},{r,y},{r,t},{x,t}};
}
// Decimal bounds are converted once, never rounded through binary division.
std::pair<__int128,__int128> fraction(std::string s) {
    auto slash=s.find('/');
    if (slash!=std::string::npos) {
        auto a=fraction(s.substr(0,slash)),b=fraction(s.substr(slash+1));
        if (a.second!=1 || b.second!=1 || b.first==0)
            throw std::invalid_argument("malformed density fraction");
        __int128 n=a.first,d=b.first;
        if (d<0) { n=-n;d=-d; }
        __int128 x=n<0?-n:n,y=d;
        while (y) { __int128 t=x%y;x=y;y=t; }
        return {n/x,d/x};
    }
    bool neg=!s.empty() && s[0]=='-'; if (neg || (!s.empty() && s[0]=='+')) s.erase(0,1);
    int exponent=0; auto e=s.find_first_of("eE");
    if (e!=std::string::npos) { exponent=std::stoi(s.substr(e+1)); s.resize(e); }
    auto dot=s.find('.');
    if (dot!=std::string::npos) { exponent-=s.size()-dot-1; s.erase(dot,1); }
    __int128 n=0,d=1;
    for (char c:s) { if (c<'0'||c>'9') throw std::invalid_argument("non-finite density bound");
        if (n>(((__int128)1<<120)-9)/10) throw std::overflow_error("density bound too precise");
        n=n*10+c-'0'; }
    if (std::abs(exponent)>30) throw std::overflow_error("density bound too precise");
    while (exponent>0) { n*=10; --exponent; } while (exponent<0) { d*=10; ++exponent; }
    __int128 a=n,b=d;
    while (b) { __int128 t=a%b;a=b;b=t; }
    return {neg ? -n/a:n/a,d/a};
}
std::vector<int64_t> coverage(api::PolygonSet& s, const bridge::WindowGrid& g) {
    const auto& data=s.get_data(); bool rect=true;
    for (const auto& p:data.paths) for (size_t k=0; k<p.size(); ++k) {
        const auto& a=p[k]; const auto& b=p[(k+1)%p.size()];
        if (a.x!=b.x && a.y!=b.y) rect=false;
    }
    std::vector<int64_t> out;
    // An installed math router may sum overlapping windows from cells (density_routed.hpp:
    // exact by construction, else false and the scan below as before).
    if (rect && (routed_window_twice_areas(s,g,out) || bridge::window_twice_areas(s,g,out))) return out;
    if (!rect) {
        std::vector<int64_t> straight, sloped;
        std::vector<uint8_t> bent(data.paths.size(),0);
        for (size_t k=0;k<data.paths.size();++k) {
            const auto& p=data.paths[k];
            for (size_t j=0;j<p.size();++j)
                if (p[j].x!=p[(j+1)%p.size()].x && p[j].y!=p[(j+1)%p.size()].y) {
                    size_t owner=data.has_valid_topology()?data.owner_idx[k]:k;
                    bent[owner]=1;
                }
        }
        int64_t row=0;
        for (size_t k=0;k<data.paths.size();++k) {
            if (data.has_valid_topology() && data.owner_idx[k]!=static_cast<int32_t>(k)) continue;
            (bent[k]?sloped:straight).push_back(row++);
        }
        if (!straight.empty()) {
            // The rectilinear polygons' windows straight from `s`, the bent ones (with their
            // holes) skipped: the same sums a copy of the rectilinear polygons gives, without
            // the copy -- nearly the whole merged layer on a chip whose few sloped shapes put it
            // here (+1.1 GB on a 51 M-vertex Metal1). The copy stays for what the sum refuses.
            std::vector<int64_t> av;
            if (data.has_valid_topology()) {
                std::vector<uint8_t> skip(data.paths.size());
                for (size_t k=0;k<data.paths.size();++k)
                    skip[k]=bent[geometry::topology::normalize_owner_index(data.owner_idx[k],data.paths.size(),k)];
                if (!routed_window_twice_areas(s,g,av,&skip) && !bridge::window_twice_areas(s,g,av,&skip))
                    av.clear();
            }
            if (av.empty()) {
                ++straight_copies;
                auto a=bridge::select_polygons(s,straight.data(),straight.size());
                av=coverage(*a,g);
            }
            auto b=bridge::select_polygons(s,sloped.data(),sloped.size());
            auto bv=coverage(*b,g);
            for (size_t k=0;k<av.size();++k) av[k]=checked((__int128)av[k]+bv[k]);
            return av;
        }
    }
    // Preserve the engine boolean's integer crossing rules for sloped rings.
    out.assign(g.nx*g.ny,0);
    const int64_t kx=g.sw/g.px+1, ky=g.sh/g.py+1;
    for (int64_t cx=0; cx<std::min(kx,g.nx); ++cx)
        for (int64_t cy=0; cy<std::min(ky,g.ny); ++cy) {
            Paths64 paths;
            for (int64_t i=cx; i<g.nx; i+=kx) for (int64_t j=cy; j<g.ny; j+=ky)
                paths.push_back(box(g.ox+i*g.px,g.oy+j*g.py,g.sw,g.sh,64));
            auto windows=boxes(0,std::move(paths)); auto hits=bridge::boolean_exact(s,*windows,1);
            const auto& d=hits->get_data();
            for (size_t k=0; k<d.paths.size(); ++k) {
                const auto& p=d.paths[k]; if (p.empty()) continue;
                int64_t x=p[0].x,y=p[0].y;
                for (const auto& v:p) { x=std::min(x,v.x); y=std::min(y,v.y); }
                const int64_t i=checked(floor_div((__int128)x-g.ox-cx*g.px,kx*g.px))*kx+cx;
                const int64_t j=checked(floor_div((__int128)y-g.oy-cy*g.py,ky*g.py))*ky+cy;
                bool hull=!d.has_valid_topology() || d.owner_idx[k]==static_cast<int32_t>(k);
                if (i>=0 && i<g.nx && j>=0 && j<g.ny)
                    out[i*g.ny+j]=checked((__int128)out[i*g.ny+j]+(hull?1:-1)*area2(p));
            }
        }
    return out;
}
}
DensityResult density(api::PolygonSet& input, api::PolygonSet* boundary, const DensityOptions& o,
                      api::PolygonSet* other, api::PolygonSet* overlap) {
    ++scans;
    if (o.sw<=0 || o.sh<=0) throw std::invalid_argument("with_density needs a positive tile_size");
    if (o.px<=0 || o.py<=0) throw std::invalid_argument("with_density needs a positive tile_step");
    if (o.px>o.sw || o.py>o.sh) throw std::invalid_argument("tile_step larger than the tile_size");
    DensityResult result; result.windows=boxes(input.get_data().layer_key,{});
    bool empty=input.get_data().paths.empty(); auto b=input.bbox();
    for (auto* extent : {other, boundary}) if (extent && !extent->get_data().paths.empty()) {
        auto c=extent->bbox();
        if (empty) b=c;
        else { b.min_x=std::min(b.min_x,c.min_x); b.min_y=std::min(b.min_y,c.min_y);
               b.max_x=std::max(b.max_x,c.max_x); b.max_y=std::max(b.max_y,c.max_y); }
        empty=false;
    }
    if (empty && !(o.origin && o.count)) return result;
    int64_t bx=(o.sw-o.px)/2, by=(o.sh-o.py)/2;
    __int128 lx=empty?0:(__int128)b.min_x-bx, ly=empty?0:(__int128)b.min_y-by;
    __int128 hx=empty?0:(__int128)b.max_x+bx, hy=empty?0:(__int128)b.max_y+by;
    int64_t nx=std::max<int64_t>(1,o.count?o.nx:checked((hx-lx+o.px-1)/o.px));
    int64_t ny=std::max<int64_t>(1,o.count?o.ny:checked((hy-ly+o.py-1)/o.py));
    if (nx==1 && ny==1) return result;
    if ((__int128)nx*ny>static_cast<__int128>(std::vector<int64_t>().max_size()))
        throw std::overflow_error("density grid too large");
    int64_t ox=checked((__int128)(o.origin?o.ox:half(lx+hx-(__int128)nx*o.px))-bx);
    int64_t oy=checked((__int128)(o.origin?o.oy:half(ly+hy-(__int128)ny*o.py))-by);
    box(ox,oy,checked((__int128)(nx-1)*o.px+o.sw),checked((__int128)(ny-1)*o.py+o.sh),o.bits);
    bridge::WindowGrid g{ox,oy,nx,ny,o.sw,o.sh,o.px,o.py};
    auto num=coverage(input,g);
    if (other) {
        auto add=coverage(*other,g);
        auto sub=overlap?coverage(*overlap,g):std::vector<int64_t>(num.size(),0);
        bool overflow=false;
#pragma omp parallel for schedule(static) reduction(||:overflow)
        for (int64_t k=0; k<static_cast<int64_t>(num.size()); ++k) {
            const __int128 value=(__int128)num[k]+add[k]-sub[k];
            if (value<INT64_MIN || value>INT64_MAX) overflow=true;
            else num[k]=static_cast<int64_t>(value);
        }
        if (overflow) throw std::overflow_error("density integer overflow");
    }
    if (o.ignore && !boundary) throw std::invalid_argument("padding_ignore needs tile_boundary");
    auto den=o.ignore?coverage(*boundary,g):std::vector<int64_t>(nx*ny,checked((__int128)2*o.sw*o.sh));
    auto lo=fraction(o.lo.empty()?"0":o.lo), hi=fraction(o.hi.empty()?"1":o.hi);
    // Keep the existing overflow refusal for exact comparisons.
    for (auto f:{lo,hi}) {
        __int128 scale=std::max(f.first<0?-f.first:f.first,f.second);
        for (size_t k=0; k<num.size(); ++k)
            if ((__int128)std::max(num[k],den[k])>(((__int128)1<<62)/scale))
                throw std::overflow_error("with_density: comparing area exactly would leave int64");
    }
    std::vector<uint8_t> keep(num.size());
#pragma omp parallel for schedule(static)
    for (int64_t k=0; k<static_cast<int64_t>(num.size()); ++k) {
        bool inside=(o.lo.empty() || (__int128)num[k]*lo.second>=(__int128)den[k]*lo.first)
                 && (o.hi.empty() || (__int128)num[k]*hi.second<=(__int128)den[k]*hi.first);
        keep[k]=den[k]>0 && (inside!=o.inverse);
    }
    Paths64 paths;
    for (size_t k=0; k<keep.size(); ++k) if (keep[k]) {
        paths.push_back(box(checked((__int128)ox+(k/ny)*(__int128)o.px),checked((__int128)oy+(k%ny)*(__int128)o.py),o.sw,o.sh,o.bits));
        result.numerator.push_back(num[k]); result.denominator.push_back(den[k]);
    }
    result.windows=boxes(input.get_data().layer_key,std::move(paths)); return result;
}
std::vector<hierarchy::TypedSpan> take_box_columns(std::vector<int64_t>& boxes) {
    auto owner = std::make_shared<std::vector<int64_t>>(std::move(boxes));
    const size_t count = owner->size() / 4;
    std::vector<hierarchy::TypedSpan> result;
    result.reserve(4);
    for (size_t field = 0; field < 4; ++field) {
        result.push_back(hierarchy::TypedSpan::from_result<hierarchy::OwnerType::KernelColumn>(
            owner, std::span(*owner).subspan(field * count, count)));
    }
    return result;
}

size_t note_width(const std::vector<std::string>& lines) {
    const auto longest = std::max_element(lines.begin(), lines.end(),
        [](const auto& left, const auto& right) { return left.size() < right.size(); });
    return longest == lines.end() ? 1 : std::max<size_t>(1, longest->size());
}

void write_note_grid(const std::vector<std::string>& lines, size_t width, uint32_t* grid) {
    // The density formatter emits ASCII. NumPy Unicode slots hold padded UCS-4.
#pragma omp parallel for schedule(static) if(lines.size() >= 8192)
    for (size_t i = 0; i < lines.size(); ++i) {
        const auto& line = lines[i];
        auto* slot = grid + i * width;
        auto* tail = std::copy(line.begin(), line.end(), slot);
        std::fill(tail, slot + width, 0);
    }
}

std::vector<uint64_t> stats(bool reset) {
    return {reset?scans.exchange(0):scans.load(), reset?straight_copies.exchange(0):straight_copies.load()};
}
}
