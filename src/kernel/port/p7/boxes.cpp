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
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace davinci::port::p7 {
namespace {
void validate(const i64* sizes, i64 n, i64 nv) {
    i64 total=0;
    for(i64 i=0;i<n;++i) {
        if(sizes[i]<=0 || sizes[i]>nv-total) throw std::invalid_argument("ring stream: invalid size");
        total+=sizes[i];
    }
    if(total!=nv) throw std::invalid_argument("ring stream: vertex count differs");
}
struct Edge { i64 x0,y0,x1,y1; };
// Exact rational intersections, rounded outward only when making the box.
__int128 numerator(const Edge& e,i64 y) {
    // Convex endpoint weights keep the intermediate in signed 128 bits
    // even when the edge spans the entire int64 coordinate range.
    return static_cast<__int128>(e.x0)*(static_cast<__int128>(e.y1)-y)
         +static_cast<__int128>(e.x1)*(static_cast<__int128>(y)-e.y0);
}
i64 floor_x(const Edge& e,i64 y) {
    __int128 a=numerator(e,y), b=static_cast<__int128>(e.y1)-e.y0;
    return static_cast<i64>(a/b-(a%b<0));
}
i64 ceil_x(const Edge& e,i64 y) {
    __int128 a=numerator(e,y), b=static_cast<__int128>(e.y1)-e.y0;
    return static_cast<i64>(a/b+(a%b>0));
}
void add_box(std::vector<i64>& out,i64 x0,i64 y0,i64 x1,i64 y1) {
    out.insert(out.end(),{x0,y0,x1,y1});
}
}
std::vector<i64> ring_boxes(const i64* x,const i64* y,i64 nv,const i64* sizes,i64 n) {
    validate(sizes,n,nv);
    auto offsets=starts(sizes,n);
    std::vector<i64> out(n*4);
    #pragma omp parallel for schedule(static)
    for(i64 r=0;r<n;++r) {
        i64 s=offsets[r],e=s+sizes[r], x0=x[s],x1=x[s],y0=y[s],y1=y[s];
        for(i64 i=s+1;i<e;++i) {
            x0=std::min(x0,x[i]); x1=std::max(x1,x[i]);
            y0=std::min(y0,y[i]); y1=std::max(y1,y[i]);
        }
        out[4*r]=x0; out[4*r+1]=y0; out[4*r+2]=x1; out[4*r+3]=y1;
    }
    return out;
}
std::vector<i64> box_rings(const i64* boxes,i64 n) {
    std::vector<i64> out(n*8);
    #pragma omp parallel for schedule(static)
    for(i64 i=0;i<n;++i) {
        auto b=boxes+4*i;
        out[4*i]=b[0];out[4*i+1]=b[0];out[4*i+2]=b[2];out[4*i+3]=b[2];
        out[4*n+4*i]=b[1];out[4*n+4*i+1]=b[3];out[4*n+4*i+2]=b[3];out[4*n+4*i+3]=b[1];
    }
    return out;
}
std::vector<i64> cover_boxes(const i64* x,const i64* y,i64 nv,const i64* sizes,i64 n) {
    validate(sizes,n,nv);
    if(!nv) return {};
    std::vector<Edge> edges;
    i64 first=0;
    for(i64 r=0;r<n;++r) {
        for(i64 i=first;i<first+sizes[r];++i) {
            i64 j=i+1==first+sizes[r]?first:i+1;
            if(y[i]<y[j]) edges.push_back({x[i],y[i],x[j],y[j]});
            else if(y[i]>y[j]) edges.push_back({x[j],y[j],x[i],y[i]});
        }
        first+=sizes[r];
    }
    std::vector<i64> levels(y,y+nv),out;
    std::sort(levels.begin(),levels.end());
    levels.erase(std::unique(levels.begin(),levels.end()),levels.end());
    for(std::size_t k=1;k<levels.size();++k) {
        i64 a=levels[k-1],b=levels[k];
        std::vector<std::size_t> cross;
        for(std::size_t i=0;i<edges.size();++i)
            if(edges[i].y0<=a && edges[i].y1>=b) cross.push_back(i);
        std::stable_sort(cross.begin(),cross.end(),[&](auto i,auto j) {
            const auto& e=edges[i];const auto& f=edges[j];
            // The sum of endpoint intersections orders straight edges at the slab midpoint.
            // Division in long double avoids overflowing products for int64 input coordinates.
            long double ex=(static_cast<long double>(numerator(e,a))+static_cast<long double>(numerator(e,b)))/(static_cast<__int128>(e.y1)-e.y0);
            long double fx=(static_cast<long double>(numerator(f,a))+static_cast<long double>(numerator(f,b)))/(static_cast<__int128>(f.y1)-f.y0);
            return ex<fx;
        });
        if(cross.size()%2) throw std::invalid_argument("cover: odd crossing count");
        for(std::size_t i=0;i<cross.size();i+=2) {
            const auto& e=edges[cross[i]];const auto& f=edges[cross[i+1]];
            add_box(out,std::min(floor_x(e,a),floor_x(e,b)),a,
                    std::max(ceil_x(f,a),ceil_x(f,b)),b);
        }
    }
    return out;
}
Tiles boxes_by_tile(const i64* boxes,i64 n,const i64* xs,i64 nx,
                    const i64* ys,i64 ny,i64 halo) {
    if(nx<1 || ny<1 || !std::is_sorted(xs,xs+nx) || !std::is_sorted(ys,ys+ny))
        throw std::invalid_argument("tile borders must be sorted and nonempty");
    --nx;--ny;
    if(nx && ny>std::numeric_limits<i64>::max()/nx) throw std::length_error("tile count overflow");
    Tiles out; out.offsets.assign(nx*ny+1,0);
    struct Range {i64 i0,i1,j0,j1;};
    std::vector<Range> ranges(n);
    for(i64 b=0;b<n;++b) {
        auto box=boxes+4*b;
        // Comparisons widened before halo arithmetic, including int32 extremes.
        auto left=[&](const i64* edges,i64 count,__int128 value) {
            return std::lower_bound(edges,edges+count,value,[](i64 v,__int128 w){return v<w;})-edges;
        };
        auto right=[&](const i64* edges,i64 count,__int128 value) {
            return std::upper_bound(edges,edges+count,value,[](__int128 v,i64 w){return v<w;})-edges;
        };
        Range r{left(xs+1,nx,static_cast<__int128>(box[0])-halo),
                right(xs,nx,static_cast<__int128>(box[2])+halo)-1,
                left(ys+1,ny,static_cast<__int128>(box[1])-halo),
                right(ys,ny,static_cast<__int128>(box[3])+halo)-1};
        ranges[b]=r;
        for(i64 i=r.i0;i<=r.i1;++i) for(i64 j=r.j0;j<=r.j1;++j) ++out.offsets[i*ny+j+1];
    }
    std::partial_sum(out.offsets.begin(),out.offsets.end(),out.offsets.begin());
    out.ids.resize(out.offsets.back()); auto at=out.offsets;
    for(i64 b=0;b<n;++b) {
        const auto& r=ranges[b];
        for(i64 i=r.i0;i<=r.i1;++i) for(i64 j=r.j0;j<=r.j1;++j) out.ids[at[i*ny+j]++]=b;
    }
    return out;
}
std::vector<i64> reached_cells(const i64* boxes,i64 n,const i64* tile,
                               i64 halo,i64 grow,i64 cell_halos,i64 grid_side) {
    if(grid_side<=0 || halo<0 || grow<0) throw std::invalid_argument("invalid reach grid");
    i64 x0=tile[0]-halo,y0=tile[1]-halo,x1=tile[2]+halo,y1=tile[3]+halo;
    if(x1<x0 || y1<y0) throw std::invalid_argument("reversed tile");
    i64 side=std::max({i64(1),cell_halos*halo,(x1-x0+grid_side)/grid_side,(y1-y0+grid_side)/grid_side});
    i64 nx=(x1-x0)/side+1,ny=(y1-y0)/side+1,stride=nx+1;
    std::vector<i64> paint((ny+1)*stride,0),out;
    for(i64 i=0;i<n;++i) {
        const auto b=boxes+4*i;
        i64 ax=std::max(b[0]-grow,x0),ay=std::max(b[1]-grow,y0);
        i64 bx=std::min(b[2]+grow,x1),by=std::min(b[3]+grow,y1);
        if(ax>bx || ay>by) continue;
        i64 lo=(ay-y0)/side*stride+(ax-x0)/side;
        i64 right=(bx-x0)/side+1,top=(by-y0)/side+1;
        ++paint[lo]; --paint[(ay-y0)/side*stride+right];
        --paint[top*stride+(ax-x0)/side]; ++paint[top*stride+right];
    }
    bool all=true;
    for(i64 y=0;y<ny;++y) for(i64 x=0;x<nx;++x) {
        auto at=y*stride+x;
        if(y) paint[at]+=paint[at-stride];
        if(x) paint[at]+=paint[at-1];
        if(x && y) paint[at]-=paint[at-stride-1];
        all=all && paint[at]>0;
    }
    if(all) return {x0,y0,x1,y1};
    for(i64 y=0;y<ny;++y) for(i64 x=0;x<nx;) {
        if(paint[y*stride+x]<=0) {++x;continue;}
        i64 first=x;
        while(x<nx && paint[y*stride+x]>0) ++x;
        add_box(out,x0+first*side,y0+y*side,std::min(x0+x*side,x1),std::min(y0+(y+1)*side,y1));
    }
    return out;
}
}  // namespace davinci::port::p7
