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

#include "port/p1/generators.hpp"
#include "api/polygon_set.hpp"
#include "bridge/edge_extend.hpp"
#include "bridge/corner_marks.hpp"
#include "bridge/ring_tidy.hpp"
#include "bridge/rings.hpp"
#include "connectivity/net_components.hpp"
#include "checks/parallel.hpp"
#include "clipper2/clipper.h"
#include "hier/index.hpp"
#include "machine/math.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <omp.h>
#include <exception>

#if defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

namespace davinci::port::p1 {
VariantSelection variant_selection(const std::vector<double>& angles,
    const std::vector<double>& magnifications, const Column& mirrors) {
    const size_t n = angles.size();
    if (magnifications.size() != n || mirrors.size() != n)
        throw std::invalid_argument("variant matrix: angle, mag and mirror differ in length");
    VariantSelection out;
    out.orthogonal.resize(n); out.quarter.resize(n);
    // The prefix is ordered by variant id, independently of worker scheduling.
    Column offsets(n + 1, 0);
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
        double remainder = std::fmod(angles[i], 90.0);
        const bool orthogonal = remainder == 0.0 && magnifications[i] == 1.0;
        out.orthogonal[i] = orthogonal;
        // Match floor division's remainder correction, including negative
        // subnormal angles whose direct division would round to negative zero.
        double quotient = (angles[i] - remainder) / 90.0;
        if (remainder < 0.0) quotient -= 1.0;
        double turns = std::floor(quotient);
        if (quotient - turns > 0.5) turns += 1.0;
        double quarter = std::fmod(turns, 4.0);
        if (quarter < 0.0) quarter += 4.0;
        out.quarter[i] = std::isfinite(quarter) ? static_cast<int64_t>(quarter) : 0;
        offsets[i + 1] = !orthogonal;
    }
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    const size_t count = static_cast<size_t>(offsets.back());
    out.nonorthogonal.resize(count); out.mirror.resize(count);
    out.angles.resize(count); out.magnifications.resize(count);
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) if (!out.orthogonal[i]) {
        const size_t slot = static_cast<size_t>(offsets[i]);
        out.nonorthogonal[slot] = i; out.mirror[slot] = mirrors[i];
        out.angles[slot] = angles[i]; out.magnifications[slot] = magnifications[i];
    }
    return out;
}

namespace {
using I = __int128;
using U = unsigned __int128;
template<class F> void parallel_rows(size_t n,F&& operation) {
    std::vector<std::exception_ptr> errors(n);
    #pragma omp parallel for schedule(static)
    for(int64_t i=0;i<static_cast<int64_t>(n);++i) {
        try {operation(static_cast<size_t>(i));}
        catch(...) {errors[i]=std::current_exception();}
    }
    for(const auto& error:errors)if(error)std::rethrow_exception(error);
}

int64_t checked(I v) {
    if (v < std::numeric_limits<int64_t>::min() || v > std::numeric_limits<int64_t>::max())
        throw std::overflow_error("generated coordinate leaves int64");
    return static_cast<int64_t>(v);
}
int64_t rounded(I n, I d) {
    if (d <= 0) throw std::invalid_argument("positive denominator required");
    return checked(n < 0 ? -((-2*n+d)/(2*d)) : (2*n+d)/(2*d));
}
U root(U v) {
    U r=0, bit=U(1)<<126;
    while (bit>v) bit>>=2;
    while (bit) {
        if (v>=r+bit) {v-=r+bit;r=(r>>1)+bit;}
        else {r>>=1;}
        bit>>=2;
    }
    return r;
}
Column offsets(const Table& in) {
    if (in.size()<3 || in[0].size()!=in[1].size())
        throw std::invalid_argument("ring columns must have equal lengths");
    Column out(in[2].size()+1,0);
    for (size_t i=0;i<in[2].size();++i) {
        if (in[2][i]<0 || I(out[i])+in[2][i]>in[0].size())
            throw std::invalid_argument("invalid ring size");
        out[i+1]=out[i]+in[2][i];
    }
    if (static_cast<size_t>(out.back())!=in[0].size())
        throw std::invalid_argument("ring sizes do not match vertices");
    return out;
}
void equal(const Table& in, size_t n) {
    if (in.size()<n) throw std::invalid_argument("missing columns");
    for (const auto& c:in) if(c.size()!=in[0].size())
        throw std::invalid_argument("columns must have equal lengths");
}
Table boxes(const Table& b, const Column& args) {
    // args = refs flag, four rational numerator/denominator pairs, dots.
    equal(b,4);
    bool refs=!args.empty() && args[0];
    bool dots=refs && args[9];
    bool grow=refs && (I(args[1])*args[6]==I(args[5])*args[2] ||
                       I(args[3])*args[8]==I(args[7])*args[4]);
    size_t n=b[0].size();
    Table out(dots?5:3);
    if(dots) for(auto& c:out)c.resize(n);
    else {out[0].resize(n*4);out[1].resize(n*4);out[2].assign(n,4);}
    parallel_rows(n,[&](size_t i) {
        int64_t x1=b[0][i], y1=b[1][i], x2=b[2][i], y2=b[3][i];
        if(refs) {
            I w=I(x2)-x1,h=I(y2)-y1;
            x2=checked(I(x1)+rounded(w*args[5],args[6]));
            y2=checked(I(y1)+rounded(h*args[7],args[8]));
            x1=checked(I(x1)+rounded(w*args[1],args[2]));
            y1=checked(I(y1)+rounded(h*args[3],args[4]));
        }
        if(dots) {out[0][i]=0;out[1][i]=x1;out[2][i]=y1;out[3][i]=x2;out[4][i]=y2;}
        else {
            int64_t lo=checked(I(std::min(x1,x2))-grow), hi=checked(I(std::max(x1,x2))+grow);
            int64_t bot=checked(I(std::min(y1,y2))-grow), top=checked(I(std::max(y1,y2))+grow);
            // The oracle reverses a positive box whole; zero-area boxes keep their initial traversal.
            bool positive=lo<hi && bot<top;
            out[0][4*i]=lo;out[0][4*i+1]=hi;out[0][4*i+2]=hi;out[0][4*i+3]=lo;
            out[1][4*i]=positive?top:bot;out[1][4*i+1]=positive?top:bot;
            out[1][4*i+2]=positive?bot:top;out[1][4*i+3]=positive?bot:top;
        }
    });
    return out;
}
void transform(Column& x,Column& y,const Column& a,const std::vector<double>& v) {
    double degrees=v[0], mag=v[1]; bool mirror=a[0];
    int64_t ox=a[1],oy=a[2]; double turns=degrees/90.;
    bool exact=mag==1 && turns==std::trunc(turns);
    int q=static_cast<int>(std::fmod(turns,4)+4)%4;
    double rad=degrees*(std::acos(-1.)/180.),ca=mag*std::cos(rad),sa=mag*std::sin(rad);
    // Validate outside the parallel region: exceptions must not cross OpenMP.
    bool bad=false;
    #pragma omp parallel for schedule(static) reduction(||:bad)
    for(int64_t i=0;i<static_cast<int64_t>(x.size());++i) {
        I px=x[i],py=mirror?-I(y[i]):I(y[i]),tx,ty;
        if(exact) {
            tx=q==0?px:q==1?-py:q==2?-px:py;
            ty=q==0?py:q==1?px:q==2?-py:-px;
        } else {
            double fx=ca*static_cast<double>(px)-sa*static_cast<double>(py);
            double fy=sa*static_cast<double>(px)+ca*static_cast<double>(py);
            if(!std::isfinite(fx)||!std::isfinite(fy)||std::abs(fx)>=std::ldexp(1.,63)||std::abs(fy)>=std::ldexp(1.,63)) {bad=true;continue;}
            tx=static_cast<int64_t>(std::round(fx));ty=static_cast<int64_t>(std::round(fy));
        }
        tx+=ox;ty+=oy;
        I low=a[3]==32?I(std::numeric_limits<int32_t>::min()):I(std::numeric_limits<int64_t>::min());
        I high=a[3]==32?I(std::numeric_limits<int32_t>::max()):I(std::numeric_limits<int64_t>::max());
        if(tx<low||tx>high||ty<low||ty>high) {bad=true;continue;}
        x[i]=static_cast<int64_t>(tx);y[i]=static_cast<int64_t>(ty);
    }
    if(bad)throw std::overflow_error("transformed: a coordinate leaves the run's width");
}
using Product = std::array<uint32_t, 16>;
Product product(std::initializer_list<U> factors) {
    Product out{};out[0]=1;
    for(U factor:factors) {
        Product next{};
        for(size_t i=0;i<out.size();++i) {
            uint64_t carry=0;
            for(size_t j=0;j<4 && i+j<out.size();++j) {
                uint64_t v=uint64_t(out[i])*uint32_t(factor>>(32*j))+next[i+j]+carry;
                next[i+j]=uint32_t(v);carry=v>>32;
            }
            size_t k=i+4;
            while(carry && k<out.size()) {uint64_t v=uint64_t(next[k])+carry;next[k++]=uint32_t(v);carry=v>>32;}
        }
        out=next;
    }
    return out;
}
int compare(Product a,Product b) {
    for(size_t i=a.size();i-->0;)if(a[i]!=b[i])return a[i]<b[i]?-1:1;
    return 0;
}
U magnitude(I a) {return U(a<0?-a:a);}
// The exact integer square root of `length2` when it has one (axis-parallel edges, 3-4-5 and the like), else
// 0: the floating root, corrected to the exact floor, then squared back. One per edge.
int64_t exact_root(U length2) {
    if (length2 == 0) return 0;
    U r = static_cast<U>(std::sqrt(static_cast<long double>(length2)));
    while (r > 0 && r * r > length2) --r;
    while ((r + 1) * (r + 1) <= length2) ++r;
    if (r * r != length2 || r > U(std::numeric_limits<int64_t>::max())) return 0;
    return static_cast<int64_t>(r);
}
int64_t unit_offset(I numerator,U length2) {
    // Round numerator / sqrt(length2) without a floating-point decision.
    // Squared comparisons use the existing widened product representation.
    const U a=magnitude(numerator), norm=root(length2);
    U lo=a/(norm+1),hi=a/std::max(U(1),norm);
    const auto square=product({a,a});
    while(lo<hi) {
        const U mid=lo+(hi-lo+1)/2;
        if(compare(product({mid,mid,length2}),square)<=0)lo=mid;
        else hi=mid-1;
    }
    const U half=2*lo+1;
    if(compare(product({a,a,4}),product({half,half,length2}))>=0)++lo;
    if(lo>U(1)<<63)throw std::overflow_error("extended: offset leaves int64");
    return checked(numerator<0?-I(lo):I(lo));
}
struct Point {int64_t x,y;};
using Contour=std::vector<Point>;
std::array<I,2> delta(Point a,Point b) {return {I(a.x)-b.x,I(a.y)-b.y};}
I cross(std::array<I,2> a,std::array<I,2> b) {return a[0]*b[1]-a[1]*b[0];}
I dot(std::array<I,2> a,std::array<I,2> b) {return a[0]*b[0]+a[1]*b[1];}
bool near_parallel(std::array<I,2> a,std::array<I,2> b) {
    U v=magnitude(cross(a,b));
    return compare(product({v,v,25}),product({16,U(dot(a,a)),U(dot(b,b))}))<0;
}
Contour smooth_one(const Contour& original,int64_t d,bool keep_hv) {
    Contour points=original;
    std::vector<size_t> ids(original.size());std::iota(ids.begin(),ids.end(),0);
    bool even=false;int barren=2;
    // Each successful pass removes a vertex, so the data bounds the pass count.
    while(points.size()>=3 && barren>0) {
        size_t n=points.size();std::vector<uint8_t> drop(n,0);
        for(size_t j=even?0:1;j<n;j+=2) {
            size_t a=(j+n-1)%n,b=(j+1)%n,w=(j+n-2)%n;
            auto e0=delta(points[j],points[a]),e2=delta(points[b],points[j]),ew=delta(points[a],points[w]);
            if(keep_hv && (!e0[0]||!e0[1]||!e2[0]||!e2[1]))continue;
            bool jog=U(dot(e0,e0))<=U(d)*d && dot(e2,ew)>0 && near_parallel(e2,ew);
            bool want=jog || cross(e2,e0)<0 || (dot(e2,e0)>0 && near_parallel(e2,e0));
            if(!want)continue;
            auto chord=delta(points[b],points[a]);U len2=dot(chord,chord);
            size_t span=(ids[b]+original.size()-ids[a])%original.size()+1;
            bool veto=false;
            for(size_t k=0;k<span && !veto;++k) {
                U v=magnitude(cross(chord,delta(original[(ids[a]+k)%original.size()],points[a])));
                veto=len2 && compare(product({v,v}),product({U(d),U(d),len2}))>0;
            }
            drop[j]=!veto;
        }
        if(even && drop[0])drop.back()=0;
        Contour next;std::vector<size_t> next_ids;
        for(size_t j=0;j<n;++j)if(!drop[j]){next.push_back(points[j]);next_ids.push_back(ids[j]);}
        barren=next.size()<n?2:barren-1;even=!even;
        points=std::move(next);ids=std::move(next_ids);
    }
    return points.size()>=3?points:Contour{};
}
// The contour as the smoothing sweep must see it: the reference's normal form
// of a polygon contour. Input: a merged contour as the union writes it (a hull
// counter-clockwise, a hole clockwise). Output: the same ring with the other
// winding (hull clockwise, hole counter-clockwise -- the sweep's concave test
// reads the turn's sign, so a hull fed counter-clockwise has every convex
// corner taken for a concave one), straight joints and repeated points
// dropped, and started at its smallest point (lowest y, then lowest x) -- the
// sweep's alternating parity counts from the first point. O(points), one pass
// each; the ring is never left under three points by the compression.
Contour smoothing_normal_form(Contour ring) {
    std::reverse(ring.begin(),ring.end());
    Contour kept;kept.reserve(ring.size());
    const size_t n=ring.size();
    for(size_t j=0;j<n;++j) {
        const Point p=ring[(j+n-1)%n],q=ring[j],r=ring[(j+1)%n];
        if(q.x==p.x && q.y==p.y)continue;               // a repeated point
        const auto in=delta(q,p),out=delta(r,q);
        if(cross(in,out)==0 && dot(in,out)>0)continue;  // a straight joint
        kept.push_back(q);
    }
    if(kept.size()>=3)ring=std::move(kept);
    const auto first=std::min_element(ring.begin(),ring.end(),[](Point a,Point b) {
        return a.y<b.y || (a.y==b.y && a.x<b.x);
    });
    std::rotate(ring.begin(),first,ring.end());
    return ring;
}
Contour round_one(Contour points,int64_t inner,int64_t outer,int64_t count) {
    // Match the oracle's single collinear compression pass before constructing arcs.
    size_t m=points.size();if(m<3)return {};
    Contour compressed;
    for(size_t j=0;j<m;++j) {
        auto a=delta(points[j],points[(j+m-1)%m]),b=delta(points[(j+1)%m],points[j]);
        if(cross(a,b)!=0 || dot(a,b)<=0)compressed.push_back(points[j]);
    }
    if(compressed.size()>=3)points=std::move(compressed);
    m=points.size();
    struct Corner {double ex,ey,l1,l2,sin,ang,rad,seg;};
    std::vector<Corner> c(m);
    for(size_t j=0;j<m;++j) {
        auto a=delta(points[j],points[(j+m-1)%m]),b=delta(points[(j+1)%m],points[j]);
        double ax=double(a[0]),ay=double(a[1]),bx=double(b[0]),by=double(b[1]);
        double l1=std::sqrt(ax*ax+ay*ay),l2=std::sqrt(bx*bx+by*by);
        ax/=l1;ay/=l1;bx/=l2;by/=l2;
        double sn=ax*by-ay*bx,cs=ax*bx+ay*by,ang=std::abs(std::atan2(sn,cs));
        double rad=sn>0?outer:inner;
        double tanhalf=std::abs(std::sin(ang*.5)/std::cos(ang*.5));
        c[j]={ax,ay,l1,l2,sn,ang,rad,rad*tanhalf};
    }
    Contour out;
    for(size_t j=0;j<m;++j) {
        auto a=c[j];double f0=std::min(a.l1/(c[(j+m-1)%m].seg+a.seg),1.);
        double f1=std::min(a.l2/(a.seg+c[(j+1)%m].seg),1.);
        double rr=std::min(f0,f1)*a.rad;
        int64_t nseg=rr>0?int64_t(std::floor(a.ang/(2.*std::acos(-1.)/count)+0.5)):0;
        if(!nseg){out.push_back(points[j]);continue;}
        double da=a.ang/nseg,tanhalf=std::abs(std::sin(a.ang*.5)/std::cos(a.ang*.5));
        double qx=points[j].x-a.ex*(tanhalf*rr),qy=points[j].y-a.ey*(tanhalf*rr);
        double nx=a.sin>0?a.ey:-a.ey,ny=a.sin>0?-a.ex:a.ex;
        double px=qx-nx*rr,py=qy-ny*rr;
        for(int64_t k=0;k<nseg;++k) {
            double aa=k*da,ab=aa+da;
            double x0=k==0?qx:px+nx*(rr*std::cos(aa))+a.ex*(rr*std::sin(aa));
            double y0=k==0?qy:py+ny*(rr*std::cos(aa))+a.ey*(rr*std::sin(aa));
            double x1=px+nx*(rr*std::cos(ab))+a.ex*(rr*std::sin(ab));
            double y1=py+ny*(rr*std::cos(ab))+a.ey*(rr*std::sin(ab));
            double mx=(x0+x1)*.5,my=(y0+y1)*.5;
            double d0=(x0-mx)*(x0-mx)+(y0-my)*(y0-my),dp=(px-mx)*(px-mx)+(py-my)*(py-my);
            double scale=dp>0?d0/dp:0.;
            double ox=mx+(mx-px)*scale,oy=my+(my-py)*scale;
            if(!std::isfinite(ox)||!std::isfinite(oy)||std::abs(ox)>=std::ldexp(1.,63)||std::abs(oy)>=std::ldexp(1.,63))
                throw std::overflow_error("rounded coordinate leaves int64");
            out.push_back({int64_t(std::trunc(ox+(ox>=0?.5:-.5))),int64_t(std::trunc(oy+(oy>=0?.5:-.5)))});
        }
    }
    return out;
}

}

Column parity(const hier::HierarchyView& h,const Column& cells) {
    auto table=hier::PlacementTable::build(h);
    std::vector<uint8_t> states(h.cell_count,0);
    Column queue;
    for(auto top:h.tops)if(!states[top]) {states[top]=1;queue.push_back(top);}
    // Each cell gains at most two parity bits. Propagate only changed cells,
    // rather than scanning the entire cell table at every hierarchy depth.
    for(size_t head=0;head<queue.size();++head) {
        const auto parent=queue[head];
        for(int64_t j=table->off[parent];j<table->off[parent+1];++j) {
            const auto& placement=table->pl[j];
            if(!placement.members())continue;
            uint8_t inherited=states[parent];
            if(placement.code>=4)inherited=((inherited&1)<<1)|((inherited&2)>>1);
            uint8_t updated=states[placement.child]|inherited;
            if(updated!=states[placement.child]) {
                states[placement.child]=updated;queue.push_back(placement.child);
            }
        }
    }
    Column out(cells.size());
    for(size_t i=0;i<cells.size();++i) {
        if(cells[i]<0 || cells[i]>=h.cell_count)throw std::out_of_range("edge cell outside hierarchy");
        if(states[cells[i]]==3)throw std::invalid_argument("edge rows have mirrored AND unmirrored images; a row-level anchored answer does not exist");
        out[i]=states[cells[i]]==2;
    }
    return out;
}

bool regular(const std::vector<double>& angles,const std::vector<double>& magnifications) {
    if(angles.size()!=magnifications.size())throw std::invalid_argument("variant columns must have equal lengths");
    int valid=1;
    #pragma omp parallel for reduction(&:valid) schedule(static)
    for(int64_t i=0;i<static_cast<int64_t>(angles.size());++i)
        valid &= magnifications[i]==1.0 && std::isfinite(angles[i]) && std::fmod(angles[i],90.0)==0.0;
    return valid;
}

bool quarter_turns(const std::vector<double>& angles) {
    int quarter=1;
    #pragma omp parallel for reduction(&:quarter) schedule(static)
    for(int64_t i=0;i<static_cast<int64_t>(angles.size());++i)
        quarter&=std::isfinite(angles[i]) && std::fmod(angles[i],90.0)==0.0;
    return quarter;
}

bool unmagnified(const std::vector<double>& magnifications) {
    int unit=1;
    #pragma omp parallel for reduction(&:unit) schedule(static)
    for(int64_t i=0;i<static_cast<int64_t>(magnifications.size());++i)unit&=magnifications[i]==1.0;
    return unit;
}

namespace {

// The ring layout of one RingSpan (int32 or int64 vertices): where each ring
// starts. One exclusive scan of the sizes. O(rings).
Column span_starts(const connectivity::RingSpan& span,machine::math::Backend& backend) {
    Column starts(span.rings);
    std::string why;
    if(span.rings && !backend.exclusive_scan(span.sizes,starts.data(),static_cast<int64_t>(span.rings),why))
        throw std::runtime_error("isolated frames: ring starts: "+why);
    return starts;
}

// Copy the rings of `span` in `order` into contiguous int64 columns: one scan
// of the permuted sizes, then one parallel pass that copies every ring to its
// new place. Inputs are a validated span and a permutation of its rings.
// O(vertices); 16 B per vertex plus 8 B per ring.
template<class W>
void gather_rings(const connectivity::RingSpan& span,const Column& starts,const Column& order,
                  machine::math::Backend& backend,Column& x,Column& y,Column& sizes) {
    const W* sx=static_cast<const W*>(span.x);
    const W* sy=static_cast<const W*>(span.y);
    const int64_t n=static_cast<int64_t>(order.size());
    sizes.resize(n);
    #pragma omp parallel for schedule(static)
    for(int64_t i=0;i<n;++i)sizes[i]=span.sizes[order[i]];
    Column placed(n);
    std::string why;
    if(n && !backend.exclusive_scan(sizes.data(),placed.data(),n,why))
        throw std::runtime_error("isolated frames: gathered starts: "+why);
    x.resize(span.vertices);y.resize(span.vertices);
    #pragma omp parallel for schedule(dynamic,256)
    for(int64_t i=0;i<n;++i) {
        const int64_t from=starts[order[i]],to=placed[i];
        for(int64_t k=0;k<sizes[i];++k) {x[to+k]=sx[from+k];y[to+k]=sy[from+k];}
    }
}

// 1. Every stored row is held in its cell's identity frame (the stored-row
//    contract the cell-frame evaluation relies on): `row_cell` gets each row's
//    cell. One parallel pass. False when a row is not so held.
bool rows_held(int64_t n,const int64_t* row_variant,const int64_t* variant_cell,int64_t variants,
               const int64_t* cell_identity,int64_t cells,Column& row_cell) {
    row_cell.assign(n,0);
    int held=1;
    #pragma omp parallel for reduction(&:held) schedule(static)
    for(int64_t r=0;r<n;++r) {
        const int64_t v=row_variant[r];
        const int64_t c=(v>=0 && v<variants)?variant_cell[v]:-1;
        const bool ok=c>=0 && c<cells && cell_identity[c]==v;
        held&=ok;
        row_cell[r]=ok?c:0;
    }
    return held;
}

// 3. The rows of each cell pairwise apart in that cell's frame (see below).
bool cell_rows_apart(const connectivity::RingSpan& stored,const Column& row_cell,int threads);

}  // namespace

bool isolated_cell_rows(const connectivity::RingSpan& stored,const int64_t* row_variant,
                        const int64_t* variant_cell,int64_t variants,const int64_t* cell_identity,
                        int64_t cells,int threads) {
    const int64_t n=static_cast<int64_t>(stored.rings);
    if(n==0)return true;
    if(n>=(int64_t(1)<<32) || cells>=(int64_t(1)<<31))return false;
    Column row_cell;
    if(!rows_held(n,row_variant,variant_cell,variants,cell_identity,cells,row_cell))return false;
    try {
        return cell_rows_apart(stored,row_cell,threads);
    } catch(const std::overflow_error&) {
        return false;
    } catch(const std::length_error&) {
        return false;
    }
}

bool isolated_frames(const connectivity::RingSpan& images,const connectivity::RingSpan& stored,
                     const int64_t* row_variant,const int64_t* variant_cell,int64_t variants,
                     const int64_t* cell_identity,int64_t cells,int threads) {
    const int64_t n=static_cast<int64_t>(stored.rings);
    if(n==0)return true;
    // The packed sort key holds the cell above the row number: both must fit.
    if(n>=(int64_t(1)<<32) || cells>=(int64_t(1)<<31) || images.rings>=(uint64_t(1)<<32))return false;
    Column row_cell;
    if(!rows_held(n,row_variant,variant_cell,variants,cell_identity,cells,row_cell))return false;
    try {
        // 2. The placed images pairwise apart: the layer joined with itself.
        Column labels(images.rings);
        connectivity::NetComponentStats image_stats;
        connectivity::net_components({images},{{0u,0u}},threads,labels.data(),image_stats);
        if(image_stats.nets!=images.rings)return false;
        return cell_rows_apart(stored,row_cell,threads);
    } catch(const std::overflow_error&) {
        return false;  // a coordinate past the join's range: no certificate
    } catch(const std::length_error&) {
        return false;
    }
}

namespace {

bool cell_rows_apart(const connectivity::RingSpan& stored,const Column& row_cell,int threads) {
    // THE THREADS BY THE GRAIN (checks::detail::kTeamGrain): the certificate runs
    // per layer an edge generator meets on a mirroring layout, mostly a cell's few
    // hundred rows -- 337 calls on GF180 caravel's comp table, each opening its
    // passes and the join's preparation on the whole team for ~0.04 ms of work.
    threads=checks::detail::threads_for(static_cast<int64_t>(stored.rings),checks::detail::kTeamGrain,
                                        threads>0?threads:omp_get_max_threads());
    const int64_t n=static_cast<int64_t>(stored.rings);
    Column labels(n);
    {
        // 3. The rows of each cell pairwise apart in that cell's frame. Rows of
        //    one cell are made adjacent by one key sort (cell above row), and
        //    each cell becomes its own layer of the stack with only its self
        //    join, so rows of different cells -- which share no frame -- are
        //    never compared.
        auto backend=machine::math::make_cpu_backend(threads>0?threads:omp_get_max_threads());
        Column keys(n);
        #pragma omp parallel for schedule(static) num_threads(threads) if(threads>1)
        for(int64_t r=0;r<n;++r)keys[r]=(row_cell[r]<<32)|r;
        std::string why;
        if(!backend->sort_keys(keys.data(),n,why))throw std::runtime_error("isolated frames: row order: "+why);
        Column order(n),sorted_cell(n);
        int adjacent=1;
        #pragma omp parallel for reduction(&:adjacent) schedule(static) num_threads(threads) if(threads>1)
        for(int64_t i=0;i<n;++i) {
            order[i]=keys[i]&0xffffffffLL;sorted_cell[i]=keys[i]>>32;
            adjacent&=order[i]==i;
        }
        Column x,y,sizes;
        connectivity::RingSpan base=stored;
        if(!adjacent) {
            const Column starts=span_starts(stored,*backend);
            if(stored.wide)gather_rings<int64_t>(stored,starts,order,*backend,x,y,sizes);
            else gather_rings<int32_t>(stored,starts,order,*backend,x,y,sizes);
            base.x=x.data();base.y=y.data();base.wide=true;base.sizes=sizes.data();
        }
        // Run heads: the first sorted row of every cell -- a mask, its scan,
        // and one parallel scatter of the marked positions.
        Column head_mask(n),head_slot(n);
        #pragma omp parallel for schedule(static) num_threads(threads) if(threads>1)
        for(int64_t i=0;i<n;++i)head_mask[i]=i==0 || sorted_cell[i]!=sorted_cell[i-1];
        if(!backend->exclusive_scan(head_mask.data(),head_slot.data(),n,why))
            throw std::runtime_error("isolated frames: cell runs: "+why);
        const int64_t runs=head_slot[n-1]+head_mask[n-1];
        Column heads(runs+1);
        #pragma omp parallel for schedule(static) num_threads(threads) if(threads>1)
        for(int64_t i=0;i<n;++i)if(head_mask[i])heads[head_slot[i]]=i;
        heads[runs]=n;
        const Column first_vertex=span_starts(base,*backend);
        std::vector<connectivity::RingSpan> layers(heads.size()-1);
        std::vector<std::pair<uint32_t,uint32_t>> joins(layers.size());
        const size_t bytes=base.wide?sizeof(int64_t):sizeof(int32_t);
        for(size_t k=0;k+1<heads.size();++k) {
            const int64_t a=heads[k],b=heads[k+1];
            const uint64_t from=static_cast<uint64_t>(first_vertex[a]);
            const uint64_t to=b<n?static_cast<uint64_t>(first_vertex[b]):base.vertices;
            connectivity::RingSpan& layer=layers[k];
            layer.x=static_cast<const char*>(base.x)+from*bytes;
            layer.y=static_cast<const char*>(base.y)+from*bytes;
            layer.wide=base.wide;layer.sizes=base.sizes+a;
            layer.rings=static_cast<size_t>(b-a);layer.vertices=to-from;
            joins[k]={static_cast<uint32_t>(k),static_cast<uint32_t>(k)};
        }
        connectivity::NetComponentStats row_stats;
        connectivity::net_components(layers,joins,threads,labels.data(),row_stats);
        return row_stats.nets==stored.rings;
    }
}

}  // namespace

bool any_mirrored(const Column& mirrors) {
    int found=0;
    #pragma omp parallel for reduction(|:found) schedule(static)
    for(int64_t i=0;i<static_cast<int64_t>(mirrors.size());++i)found|=mirrors[i]!=0;
    return found;
}

bool simple_rings(const Table& rings) {
    const Column off=offsets(rings);  // validates the three ring columns
    const size_t n=rings[2].size(),vertices=rings[0].size();
    if(std::any_of(rings[2].begin(),rings[2].end(),[](int64_t s) {return s<3;}))return false;
    // One key per vertex, (ring, x, y): a ring repeats a vertex exactly when
    // two neighbours of the sorted key column are equal.
    Column ring_of(vertices);
    parallel_rows(n,[&](size_t r) {std::fill(ring_of.begin()+off[r],ring_of.begin()+off[r+1],static_cast<int64_t>(r));});
    std::vector<int64_t> order(vertices);
    std::iota(order.begin(),order.end(),int64_t(0));
    const auto key=[&](int64_t v) {return std::tie(ring_of[v],rings[0][v],rings[1][v]);};
    std::sort(order.begin(),order.end(),[&](int64_t a,int64_t b) {return key(a)<key(b);});
    int repeated=0;
    #pragma omp parallel for reduction(|:repeated) schedule(static)
    for(int64_t k=1;k<static_cast<int64_t>(vertices);++k)repeated|=key(order[k-1])==key(order[k]);
    return !repeated;
}

bool generator_commutes(const Table& p,const std::vector<double>& angles,
                        const std::vector<double>& mags,int op,
                        const Column& args,const std::vector<double>& values) {
    if(p.size()!=10 || angles.size()!=mags.size() || p[0].size()!=angles.size())
        throw std::invalid_argument("generator placement columns differ in length");
    // Columns: mirrors, reserved, SREF x/y, AREF x/y, column step x/y,
    // row step x/y. No array is expanded to establish this certificate.
    if(op==3) {
        if(args.size()!=4 || values.size()!=2 || values[1]!=1.0
           || std::fmod(values[0],90.0)!=0.0)return false;
        const auto matrix=[](double angle,bool mirror) {
            int q=static_cast<int>(std::fmod(angle/90.0,4.0)+4)%4;
            int s=mirror?-1:1;
            return std::array<int,4>{q==0?1:q==2?-1:0,q==1?-s:q==3?s:0,
                                     q==1?1:q==3?-1:0,q==0?s:q==2?-s:0};
        };
        const auto a=matrix(values[0],args[0]);
        for(size_t v=0;v<angles.size();++v) {
            if(mags[v]!=1.0 || !std::isfinite(angles[v]) || std::fmod(angles[v],90.0)!=0.0)return false;
            const auto b=matrix(angles[v],p[0][v]);
            for(int i=0;i<2;++i)for(int j=0;j<2;++j)
                if(a[2*i]*b[j]+a[2*i+1]*b[2+j]!=b[2*i]*a[j]+b[2*i+1]*a[2+j])return false;
            if(I(b[0])*args[1]+I(b[1])*args[2]!=args[1]
               || I(b[2])*args[1]+I(b[3])*args[2]!=args[2])return false;
        }
        // The linear part must fix every placement offset and lattice step.
        for(size_t c=2;c<10;c+=2) {
            if(p[c].size()!=p[c+1].size())throw std::invalid_argument("unequal placement coordinates");
            for(size_t r=0;r<p[c].size();++r)
                if(I(a[0])*p[c][r]+I(a[1])*p[c+1][r]!=p[c][r]
                   || I(a[2])*p[c][r]+I(a[3])*p[c+1][r]!=p[c+1][r])return false;
        }
        return true;
    }
    for(size_t v=0;v<angles.size();++v)
        if(mags[v]!=1.0 || angles[v]!=0.0 || p[0][v])return false;
    if(op==1)return true;
    if(op!=4 || args.size()!=2)return false;
    for(size_t c=2;c<10;++c) {
        const int64_t grid=args[c%2];
        if(grid>0)for(int64_t value:p[c])if(value%grid)return false;
    }
    return true;
}

// Tidy calls corner_frames made (corner_frame_tidy_call_count): one per call.
static std::atomic<int64_t> corner_frame_tidy_calls{0};
Table corner_frames(uint32_t key,const Table& input,const Column& frames,
                    const Column& identities,const std::vector<double>& angles) {
    offsets(input);
    if(frames.size()!=input[2].size())throw std::invalid_argument("corner frames must match ring rows");
    uint32_t wanted=0;
    for(double a:angles) {
        if(!std::isfinite(a) || std::fmod(a,45.0)!=0 || a< -180 || a>180)
            throw std::invalid_argument("corners: angle has no exact rational tangent");
        wanted|=uint32_t(1)<<static_cast<int>((a+180)/45);
    }
    std::vector<bridge::RingStream> answers;Column answer_frames;
    bridge::corner_marks_per_frame(key,input[0].data(),input[1].data(),input[2].data(),input[2].size(),
        input[0].size(),frames.data(),wanted,1,answers,answer_frames);
    // EVERY FRAME'S MARKERS TIDIED IN ONE CALL: tidy_rings works ring by ring
    // and answers one ring per ring, in order, so the frames' rings joined and
    // tidied once are the same rings as tidied frame by frame -- as release
    // 1.2.0 tidied the whole answer once (hier/rowlocal.py _host_corners ->
    // hier/builders.py host_deep_generated). Frame by frame, each call started a
    // team of every thread for a few rings: on caravel_18100002's PL.6 (79,960
    // resolved rows) 2.4 s and ~16 CPU-s a call around a 0.3 s kernel.
    // Counted (corner_frame_tidy_calls). Memory: the joined markers once.
    Column jx,jy,jsizes,owner;
    for(size_t i=0;i<answers.size();++i) {
        int64_t frame=answer_frames[i];
        if(frame<0 || static_cast<size_t>(frame)>=identities.size())throw std::out_of_range("corner frame outside identity table");
        auto& r=answers[i];
        jx.insert(jx.end(),r.x.begin(),r.x.end());jy.insert(jy.end(),r.y.begin(),r.y.end());
        jsizes.insert(jsizes.end(),r.sizes.begin(),r.sizes.end());owner.insert(owner.end(),r.sizes.size(),identities[frame]);
        r=bridge::RingStream{};
    }
    Table out(4);
    bridge::tidy_rings(jx.data(),jy.data(),jsizes.data(),static_cast<int64_t>(jsizes.size()),true,true,
                       omp_get_max_threads(),out[0],out[1],out[2]);
    corner_frame_tidy_calls.fetch_add(1,std::memory_order_relaxed);
    out[3]=std::move(owner);
    return out;
}
int64_t corner_frame_tidy_call_count(){return corner_frame_tidy_calls.load(std::memory_order_relaxed);}

Table generator_frames(uint32_t key,const Table& input,const Column& frames,
                       const Column& identities,int op,const Column& args) {
    offsets(input);
    if(frames.size()!=input[2].size())
        throw std::invalid_argument("generator frames must match ring rows");
    // Rows grouped by frame with one key sort (frame above row): frames in
    // ascending order, rows ascending within each -- the order the frames
    // were answered in before -- then one pass splits at the frame changes.
    const int64_t n=static_cast<int64_t>(frames.size());
    if(static_cast<uint64_t>(n)>=(uint64_t(1)<<32) || identities.size()>=(size_t(1)<<31))
        throw std::length_error("generator frames: more rows or frames than the frame key holds");
    Column keys(n);
    int valid=1;
    #pragma omp parallel for reduction(&:valid) schedule(static)
    for(int64_t r=0;r<n;++r) {
        const int64_t f=frames[r];
        const bool ok=f>=0 && static_cast<size_t>(f)<identities.size() && identities[f]>=0;
        valid&=ok;
        keys[r]=ok?((f<<32)|r):0;
    }
    if(!valid)throw std::out_of_range("generator frame outside identity table");
    {
        std::string why;
        auto backend=machine::math::make_cpu_backend(omp_get_max_threads());
        if(n && !backend->sort_keys(keys.data(),n,why))throw std::runtime_error("generator frames: "+why);
    }
    std::vector<Column> rows;Column owners;
    for(int64_t i=0;i<n;++i) {
        const int64_t frame=keys[i]>>32;
        if(i==0 || frame!=(keys[i-1]>>32)) {rows.emplace_back();owners.push_back(identities[frame]);}
        rows.back().push_back(keys[i]&0xffffffffLL);
    }
    std::vector<Table> answers(rows.size());
    parallel_rows(rows.size(),[&](size_t i) {
        Table local=gather(input,rows[i]);
        if(op==6) {
            auto result=curved_columns(key,local,op,args);
            bridge::RingStream stream;
            bridge::rings_from_polygon_set(*result,stream);
            answers[i]={std::move(stream.x),std::move(stream.y),std::move(stream.sizes)};
            return;
        }
        auto region=bridge::polygon_set_from_rings(key,local[0].data(),local[1].data(),
            local[2].data(),local[2].size(),true);
        if(op==1) {
            bridge::RingStream stream;
            bridge::rings_from_polygon_set(*region,stream);
            answers[i]=rings({stream.x,stream.y,stream.sizes},1,args,{});
        } else {
            auto result=op==9?hulls(*region):curved(*region,key,op,args);
            bridge::RingStream stream;
            bridge::rings_from_polygon_set(*result,stream);
            answers[i]={std::move(stream.x),std::move(stream.y),std::move(stream.sizes)};
        }
    });
    Table out(4);
    for(size_t i=0;i<answers.size();++i) {
        for(int c=0;c<3;++c)
            out[c].insert(out[c].end(),answers[i][c].begin(),answers[i][c].end());
        out[3].insert(out[3].end(),answers[i][2].size(),owners[i]);
    }
    return out;
}

Table select(const Table& in,const Column& rows) {
    equal(in,1);Table out(in.size());
    for(auto r:rows)if(r<0 || static_cast<size_t>(r)>=in[0].size())
        throw std::out_of_range("column row out of range");
    for(auto& c:out)c.resize(rows.size());
    #pragma omp parallel for schedule(static)
    for(int64_t i=0;i<static_cast<int64_t>(rows.size());++i)
        for(size_t k=0;k<in.size();++k)out[k][i]=in[k][rows[i]];
    return out;
}

Table metadata(const Column& sizes) {
    Table out(3);out[0].resize(sizes.size()+1,0);out[1].assign(sizes.size(),0);out[2]=sizes;
    for(size_t i=0;i<sizes.size();++i) {
        if(sizes[i]<0)throw std::invalid_argument("negative ring size");
        out[0][i+1]=checked(I(out[0][i])+sizes[i]);
    }
    return out;
}
Table gather(const Table& in,const Column& rows) {
    Column off=offsets(in),target(rows.size()+1,0); Table out(3);
    out[2].resize(rows.size());
    for(size_t i=0;i<rows.size();++i) {
        auto r=rows[i];
        if(r<0||static_cast<size_t>(r)>=in[2].size())throw std::out_of_range("polygon row out of range");
        out[2][i]=in[2][r];target[i+1]=checked(I(target[i])+in[2][r]);
    }
    out[0].resize(target.back());out[1].resize(target.back());
    parallel_rows(rows.size(),[&](size_t i) {
        auto r=rows[i];
        for(int k=0;k<2;++k)std::copy(in[k].begin()+off[r],in[k].begin()+off[r+1],out[k].begin()+target[i]);
    });
    return out;
}

std::unique_ptr<api::PolygonSet> hulls(api::PolygonSet& in) { return in.hulls(); }

std::unique_ptr<api::PolygonSet> curved(api::PolygonSet& in,uint32_t key,int op,const Column& args) {
    bridge::RingStream stream;bridge::hull_and_hole_rings_from_polygon_set(in,stream);
    Table data={stream.x,stream.y,stream.sizes};Column off=offsets(data);
    for(size_t r=0;r<data[2].size();++r)for(int k=0;k<2;++k)
        // The alternating smoothing sweep starts at the contour's first
        // vertex. Change winding while retaining that starting vertex.
        std::reverse(data[k].begin()+off[r]+1,data[k].begin()+off[r+1]);
    Table out=rings(data,op,args,{});off=offsets(out);
    for(size_t r=0;r<out[2].size();++r)for(int k=0;k<2;++k)
        std::reverse(out[k].begin()+off[r],out[k].begin()+off[r+1]);
    return bridge::polygon_set_from_spans(key,out[0].data(),out[1].data(),
        out[2].data(),out[2].size(),out[0].size(),true);
}

std::unique_ptr<api::PolygonSet> curved_columns(uint32_t key,const Table& in,int op,const Column& args) {
    Column off=offsets(in), component(in[2].size());
    connectivity::RingSpan span{in[0].data(),in[1].data(),true,in[2].data(),in[2].size(),in[0].size()};
    connectivity::NetComponentStats stats;
    connectivity::net_components({span},{{0,0}},omp_get_max_threads(),component.data(),stats);
    std::vector<std::vector<int64_t>> groups(stats.nets);
    for(size_t r=0;r<component.size();++r)groups[component[r]].push_back(r);
    std::vector<Table> output(groups.size());
    auto area_of=[&](int64_t r) {
        I area=0;
        for(int64_t j=off[r];j<off[r+1];++j) {
            int64_t next=j+1==off[r+1]?off[r]:j+1;
            area+=(I(in[0][j])-in[0][off[r]])*(I(in[1][next])-in[1][off[r]])
                 -(I(in[0][next])-in[0][off[r]])*(I(in[1][j])-in[1][off[r]]);
        }
        return area;
    };
    // The preserved split carries isolated simple rows through without a
    // union. Their original starting vertex controls smoothing's parity.
    parallel_rows(groups.size(),[&](size_t g) {
        const auto& rows=groups[g];
        bool simple=rows.size()==1;
        if(simple) {
            std::set<std::pair<int64_t,int64_t>> seen;
            for(int64_t j=off[rows[0]];j<off[rows[0]+1];++j)
                if(!seen.emplace(in[0][j],in[1][j]).second){simple=false;break;}
        }
        Clipper2Lib::Paths64 paths;
        for(int64_t r:rows) {
            Clipper2Lib::Path64 path;
            for(int64_t j=off[r];j<off[r+1];++j)path.emplace_back(in[0][j],in[1][j]);
            if(area_of(r)<0)std::reverse(path.begin(),path.end());
            paths.push_back(std::move(path));
        }
        if(!simple) {
            Clipper2Lib::Clipper64 clipper;
            // The preserved split retains straight joints. Dropping one
            // changes the alternating candidate positions in smoothing.
            clipper.PreserveCollinear(true);
            clipper.AddSubject(paths);paths.clear();
            clipper.Execute(Clipper2Lib::ClipType::Union,Clipper2Lib::FillRule::Positive,paths);
            // Coincident input edges can hide one another's straight
            // joints even with PreserveCollinear. The old edge split keeps
            // every input vertex on the resulting boundary. A vertex on an
            // output edge lies in both the edge's x-slab and its y-slab, so
            // the vertices are indexed both ways (two sorted columns) and
            // each edge scans only the narrower slab: a horizontal or a
            // vertical edge reads just the vertices on its own line, where
            // one x-ordered scan read every vertex below the edge's x-range
            // (O(edges x vertices) on long edges). The same vertices are
            // found, so the answer is unchanged.
            std::vector<std::pair<int64_t,int64_t>> by_x,by_y;
            for(int64_t r:rows)for(int64_t j=off[r];j<off[r+1];++j) {
                by_x.emplace_back(in[0][j],in[1][j]);by_y.emplace_back(in[1][j],in[0][j]);
            }
            std::sort(by_x.begin(),by_x.end());by_x.erase(std::unique(by_x.begin(),by_x.end()),by_x.end());
            std::sort(by_y.begin(),by_y.end());by_y.erase(std::unique(by_y.begin(),by_y.end()),by_y.end());
            constexpr int64_t lowest=std::numeric_limits<int64_t>::min(),highest=std::numeric_limits<int64_t>::max();
            for(auto& path:paths) {
                Clipper2Lib::Path64 expanded;
                for(size_t j=0;j<path.size();++j) {
                    auto a=path[j],b=path[(j+1)%path.size()];
                    Clipper2Lib::Path64 on{a};
                    const int64_t x0=std::min(a.x,b.x),x1=std::max(a.x,b.x);
                    const int64_t y0=std::min(a.y,b.y),y1=std::max(a.y,b.y);
                    const auto xa=std::lower_bound(by_x.begin(),by_x.end(),std::make_pair(x0,lowest));
                    const auto xb=std::upper_bound(by_x.begin(),by_x.end(),std::make_pair(x1,highest));
                    const auto ya=std::lower_bound(by_y.begin(),by_y.end(),std::make_pair(y0,lowest));
                    const auto yb=std::upper_bound(by_y.begin(),by_y.end(),std::make_pair(y1,highest));
                    const auto consider=[&](int64_t x,int64_t y) {
                        if((x==b.x && y==b.y) || x<x0 || x>x1 || y<y0 || y>y1)return;
                        if((I(x)-a.x)*(I(b.y)-a.y)==(I(y)-a.y)*(I(b.x)-a.x))on.emplace_back(x,y);
                    };
                    if(xb-xa<=yb-ya) {for(auto at=xa;at!=xb;++at)consider(at->first,at->second);}
                    else {for(auto at=ya;at!=yb;++at)consider(at->second,at->first);}
                    std::sort(on.begin(),on.end(),[&](auto p,auto q) {
                        return a.x!=b.x?(b.x>a.x?p.x<q.x:p.x>q.x):(b.y>a.y?p.y<q.y:p.y>q.y);
                    });
                    on.erase(std::unique(on.begin(),on.end(),[](auto p,auto q){return p.x==q.x && p.y==q.y;}),on.end());
                    expanded.insert(expanded.end(),on.begin(),on.end());
                }
                path=std::move(expanded);
            }
        }
        output[g].resize(3);
        for(auto& path:paths) {
            if(!simple && !path.empty()) {
                auto edge_key=[&](size_t j) {
                    auto a=std::make_pair(path[j].x,path[j].y);
                    auto b=std::make_pair(path[(j+1)%path.size()].x,path[(j+1)%path.size()].y);
                    if(b<a)std::swap(a,b);
                    return std::make_tuple(a.first,a.second,b.first,b.second);
                };
                size_t first=0;
                for(size_t j=1;j<path.size();++j)if(edge_key(j)<edge_key(first))first=j;
                std::rotate(path.begin(),path.begin()+first,path.end());
            }
            Contour contour;
            for(auto p:path)contour.push_back({p.x,p.y});
            if(op==6) {
                // Smoothed in the contour's normal form, which is already
                // wound the way the answer is written.
                contour=smooth_one(smoothing_normal_form(std::move(contour)),args[0],args[1]);
                if(contour.size()<3)continue;
                output[g][2].push_back(contour.size());
                for(auto p:contour) {output[g][0].push_back(p.x);output[g][1].push_back(p.y);}
                continue;
            }
            contour=round_one(contour,args[0],args[1],args[2]);
            if(contour.size()<3)continue;
            output[g][2].push_back(contour.size());
            for(auto at=contour.rbegin();at!=contour.rend();++at) {
                output[g][0].push_back(at->x);output[g][1].push_back(at->y);
            }
        }
    });
    Table out(3);
    for(auto& group:output)for(size_t k=0;k<3;++k)
        out[k].insert(out[k].end(),group[k].begin(),group[k].end());
    return bridge::polygon_set_from_spans(key,out[0].data(),out[1].data(),out[2].data(),
                                         out[2].size(),out[0].size(),true);
}

Table pairs(const Table& in,const Column& rows,int side) {
    bool selected=side>=2; side%=2;
    equal(in,9); size_t n=selected?rows.size():in[0].size(); Table out(5);
    for(auto& c:out)c.resize(n);
    parallel_rows(n,[&](size_t i) {
        auto r=selected?rows[i]:static_cast<int64_t>(i);
        if(r<0||static_cast<size_t>(r)>=in[0].size())throw std::out_of_range("pair row out of range");
        bool less=std::tie(in[5][r],in[4][r],in[7][r],in[6][r])<std::tie(in[1][r],in[0][r],in[3][r],in[2][r]);
        int k=(side ^ (in[8][r] && less))?4:0;
        out[0][i]=r;
        for(int j=0;j<4;++j)out[j+1][i]=in[k+j][r];
    });
    return out;
}

Table edges(const Table& in,int op,const Column& args,const std::vector<double>& values) {
    equal(in,5); size_t n=in[0].size();
    if(op==0)return in;
    if(op==1) {
        Table b(4);for(auto& c:b)c.resize(n);
        #pragma omp parallel for schedule(static)
        for(int64_t i=0;i<static_cast<int64_t>(n);++i) {
            b[0][i]=std::min(in[1][i],in[3][i]);b[1][i]=std::min(in[2][i],in[4][i]);
            b[2][i]=std::max(in[1][i],in[3][i]);b[3][i]=std::max(in[2][i],in[4][i]);
        }
        return boxes(b,args);
    }
    if(op==2) {
        Table out(3); out[2].assign(n,4);
        out[0].resize(n*4);out[1].resize(n*4);
        parallel_rows(n,[&](size_t i) {
            I dx=checked(I(in[3][i])-in[1][i]);
            I dy=checked(I(in[4][i])-in[2][i]);
            if(!dx && !dy)dx=1;
            const U length2=U(dx*dx)+U(dy*dy);
            // unit_offset rounds numerator / sqrt(length2) half away from zero, exactly. When the root is an
            // integer N that rounding is `rounded(numerator, N)` -- the same value, one division instead of a
            // root and a search of widened products per corner coordinate (eight per edge).
            const int64_t norm = exact_root(length2);
            (norm ? extend_exact_edges : extend_searched_edges).fetch_add(1, std::memory_order_relaxed);
            // Begin / end are the stored edge's own: a deep row is extruded in
            // its cell's frame and its variant then places it.
            const I before=args[0],after=args[1];
            const I along[]={-before,after,after,-before};
            const I normal[]={I(args[2]),I(args[2]),-I(args[3]),-I(args[3])};
            for(int j=0;j<4;++j) {
                // Round the combined offset once. Rounding its components
                // separately introduces one-dbu slivers on sloped edges.
                const I nx=along[j]*dx-normal[j]*dy, ny=along[j]*dy+normal[j]*dx;
                const int64_t x=norm?rounded(nx,norm):unit_offset(nx,length2);
                const int64_t y=norm?rounded(ny,norm):unit_offset(ny,length2);
                const bool end=j==1 || j==2;
                out[0][i*4+j]=checked(I(in[end?3:1][i])+x);
                out[1][i*4+j]=checked(I(in[end?4:2][i])+y);
            }
        });
        Table tidied(3);
        bridge::tidy_rings(out[0].data(),out[1].data(),out[2].data(),n,false,true,omp_get_max_threads(),
                           tidied[0],tidied[1],tidied[2]);
        return tidied;
    }
    Table out=in;
    if(op==3) {transform(out[1],out[2],args,values);transform(out[3],out[4],args,values);return out;}
    if(op==4) {
        int64_t length=args[0],p=args[1],q=args[2]; int requested_anchor=args[3];
        I reach=0;
        for(size_t i=0;i<n;++i) {
            reach=std::max(reach,I(magnitude(I(in[3][i])-in[1][i])));
            reach=std::max(reach,I(magnitude(I(in[4][i])-in[2][i])));
        }
        if(compare(product({U(reach),magnitude(I(length)),U(1)<<16}),product({U(1)<<61}))>=0)
            throw std::overflow_error("centers: a length argument this large cannot be scaled against an edge this long inside int64");
        // Match the reference body's rational and integer-bracket branches.
        parallel_rows(n,[&](size_t i) {
            const int anchor=requested_anchor;  // the stored edge's start / end, also for a deep row
            I dx=I(in[3][i])-in[1][i],dy=I(in[4][i])-in[2][i];
            U r2=U(dx*dx+dy*dy);
            bool frac=U(I(p)*p)*r2>=U(length)*length*U(q)*q;
            for(int axis=0;axis<2;++axis) {
                I start=in[axis+1][i],end=in[axis+3][i],d=end-start;
                auto endpoint=[&](bool first)->int64_t {
                    I base=anchor==0?start+end:2*(anchor==1?start:end);
                    I sign=anchor==0?(first?-1:1):anchor==1?1:-1;
                    if((anchor==1 && first) || (anchor==2 && !first))return checked(anchor==1?start:end);
                    if(!r2)return checked(start);
                    if(frac)return rounded(base*q+sign*d*p*(anchor?2:1),2*q);
                    U scaled_root=root(r2<<32);
                    I low=std::max(U(1),scaled_root);
                    I high=std::max(U(1),scaled_root+(scaled_root*scaled_root!=(r2<<32)));
                    I num=sign*d*(I(length)*65536)*(anchor?2:1);
                    int64_t answer=rounded(base*low+num,2*low);
                    if(answer!=rounded(base*high+num,2*high))
                        throw std::overflow_error("segment integer bracket does not decide an endpoint");
                    return answer;
                };
                out[axis+1][i]=endpoint(true);out[axis+3][i]=endpoint(false);
            }
        });
        out.resize(5);
        return out;
    }
    throw std::invalid_argument("unknown edge generator");
}

Table rings(const Table& in,int op,const Column& args,const std::vector<double>& values) {
    Column off=offsets(in);size_t n=in[2].size();
    if(op==0)return in;
    if(op==10) {
        // Each ring as a merge leaves an isolated shape: straight joints
        // dropped and wound as a layer stores it, one ring out per ring in
        // (bridge::tidy_rings, parallel over rings). A stored row may carry a
        // vertex that is collinear in its cell's frame; placed off the quarter
        // turn that vertex rounds off the line, so the shape a cell-frame
        // measure selects is answered tidied, as the deep merge holds it.
        Table out(3);
        bridge::tidy_rings<int64_t>(in[0].data(),in[1].data(),in[2].data(),static_cast<int64_t>(n),
                                    true,true,omp_get_max_threads(),out[0],out[1],out[2]);
        if(out[2].size()!=n)throw std::logic_error("ring tidy changed the ring count");
        return out;
    }
    if(op==1) {
        Table b(4);for(auto& c:b)c.resize(n);
        parallel_rows(n,[&](size_t r) {
            if(off[r]==off[r+1])throw std::invalid_argument("empty ring has no extent");
            auto xx=std::minmax_element(in[0].begin()+off[r],in[0].begin()+off[r+1]);
            auto yy=std::minmax_element(in[1].begin()+off[r],in[1].begin()+off[r+1]);
            b[0][r]=*xx.first;b[2][r]=*xx.second;b[1][r]=*yy.first;b[3][r]=*yy.second;
        });
        return boxes(b,args);
    }
    if(op==2) {
        Table b(4);
        for(size_t r=0;r<n;++r)for(int64_t j=off[r];j<off[r+1];++j) {
            int64_t prev=j==off[r]?off[r+1]-1:j-1,next=j+1==off[r+1]?off[r]:j+1;
            I ax=I(in[0][j])-in[0][prev],ay=I(in[1][j])-in[1][prev];
            I bx=I(in[0][next])-in[0][j],by=I(in[1][next])-in[1][j];
            I cross=ax*by-bx*ay,dot=ax*bx+ay*by;
            if(!cross && dot>0)continue;
            bool keep=false;
            for(double a:values) {
                if(std::fmod(a,45.)!=0 || a < -180 || a>180)throw std::invalid_argument("corners: angle has no exact rational tangent");
                int k=static_cast<int>(a/45.);
                bool match=k==0?!cross&&dot>0:k==4||k==-4?!cross&&dot<0:
                    k==2?cross>0&&!dot:k==-2?cross<0&&!dot:
                    k==1?cross>0&&dot>0&&cross==dot:k==-1?cross<0&&dot>0&&-cross==dot:
                    k==3?cross>0&&dot<0&&cross==-dot:cross<0&&dot<0&&cross==dot;
                keep|=match;
            }
            if(keep){b[0].push_back(in[0][j]-1);b[1].push_back(in[1][j]-1);b[2].push_back(in[0][j]+1);b[3].push_back(in[1][j]+1);}
        }
        return boxes(b,{});
    }
    if(op==8) {
        // A raw keyhole splits internally, without merging with another input row.
        std::vector<bridge::RingStream> result(n);
        parallel_rows(n,[&](size_t r) {
            int64_t count=in[2][r];
            auto one=bridge::polygon_set_from_rings(0,in[0].data()+off[r],in[1].data()+off[r],&count,1,true);
            bridge::hull_and_hole_rings_from_polygon_set(*one,result[r]);
        });
        Table out(3);
        for(auto& row:result) {
            out[0].insert(out[0].end(),row.x.begin(),row.x.end());
            out[1].insert(out[1].end(),row.y.begin(),row.y.end());
            out[2].insert(out[2].end(),row.sizes.begin(),row.sizes.end());
        }
        return out;
    }
    if(op==5 || op==6) {
        std::vector<Contour> results(n);
        // Independent contours are the vectorization axis; flatten only once after the pass.
        parallel_rows(n,[&](size_t r) {
            Contour contour;
            for(int64_t j=off[r];j<off[r+1];++j)contour.push_back({in[0][j],in[1][j]});
            results[r]=op==5?round_one(contour,args[0],args[1],args[2]):smooth_one(contour,args[0],args[1]);
        });
        Table out(3);
        for(const auto& contour:results)if(!contour.empty()) {
            out[2].push_back(contour.size());
            for(auto p:contour){out[0].push_back(p.x);out[1].push_back(p.y);}
        }
        return out;
    }
    Table out=in;
    if(op==3) {
        transform(out[0],out[1],args,values);
        if(args[0])for(size_t r=0;r<n;++r)for(int k=0;k<2;++k)
            std::reverse(out[k].begin()+off[r],out[k].begin()+off[r+1]);
        return out;
    }
    if(op==4) {
        for(int k=0;k<2;++k)if(args[k]>0)for(auto& v:out[k]) {
            I grid=args[k],quot=I(v)/grid,rem=I(v)%grid;
            if(rem<0){rem+=grid;--quot;}
            if(2*rem>=grid)++quot;
            v=checked(quot*grid);
        }
        return out;
    }
    if(op==7) {
        Table e(5);for(auto& c:e)c.resize(in[0].size());
        for(size_t r=0;r<n;++r)for(int64_t j=off[r];j<off[r+1];++j) {
            int64_t prev=j==off[r]?off[r+1]-1:j-1;
            e[0][j]=r;e[1][j]=in[0][prev];e[2][j]=in[1][prev];e[3][j]=in[0][j];e[4][j]=in[1][j];
        }
        return e;
    }
    if(op==9) {
        // Cell-frame boundary edges of rows that are their own merged shapes:
        // each ring tidied as a layer stores it (straight joints dropped,
        // wound clockwise; one row in, one ring out), then one directed edge
        // per vertex, previous vertex to this one, tagged with its row.
        Table tidied(3);
        bridge::tidy_rings(in[0].data(),in[1].data(),in[2].data(),static_cast<int64_t>(n),true,true,
                           omp_get_max_threads(),tidied[0],tidied[1],tidied[2]);
        const Column toff=offsets(tidied);
        Table e(5);for(auto& c:e)c.resize(tidied[0].size());
        parallel_rows(n,[&](size_t r) {
            for(int64_t j=toff[r];j<toff[r+1];++j) {
                const int64_t prev=j==toff[r]?toff[r+1]-1:j-1;
                e[0][j]=static_cast<int64_t>(r);e[1][j]=tidied[0][prev];e[2][j]=tidied[1][prev];
                e[3][j]=tidied[0][j];e[4][j]=tidied[1][j];
            }
        });
        return e;
    }
    throw std::invalid_argument("unknown ring generator");
}
}
