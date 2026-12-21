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

#include "port/p1/generators_detail.hpp"

namespace davinci::port::p1 {

void InputTable::resize(size_t fields) {
    storage_.resize(fields);
    fields_.resize(fields);
}

void InputTable::set(size_t field, stream::StreamColumn source, const hierarchy::CheckedView* pin) {
    if (pin && !pin->writable && source.width == sizeof(int64_t) && source.stride == sizeof(int64_t) &&
        !source.swapped && reinterpret_cast<uintptr_t>(source.data) % alignof(int64_t) == 0 &&
        !source.is_unsigned) {
        pins_.push_back(*pin);
        fields_[field] = {reinterpret_cast<const int64_t*>(source.data), static_cast<size_t>(source.count)};
        return;
    }
    stream::fill64(storage_[field], source);
    fields_[field] = storage_[field];
}

void InputTable::zeros(size_t field) {
    storage_[field].resize(fields_.front().size(), 0);
    fields_[field] = storage_[field];
}

Table InputTable::take() {
    for (size_t i = 0; i < fields_.size(); ++i) {
        if (!fields_[i].empty() && storage_[i].empty())
            storage_[i].assign(fields_[i].begin(), fields_[i].end());
    }
    return std::move(storage_);
}

hierarchy::TypedSpan result_column(Column& values, int width) {
    const auto n = values.size();
    hierarchy::TypedSpan result;
    if (width == 32) {
        if (!p2::take_resolved_coordinate(values, true, result))
            throw std::overflow_error("generated coordinate leaves the run's 32-bit width");
        return result;
    }
    if (width == 33) {
        uint32_t* dest;
        result = p2::allocate_column(n, dest);
        if (!geom::copy_u32(values.data(), n, dest))
            throw std::overflow_error("row metadata exceeds uint32");
    } else if (width == 8) {
        bool* dest;
        result = p2::allocate_column(n, dest);
        static_assert(sizeof(bool) == sizeof(uint8_t));
        geom::copy_bytes(values.data(), n, reinterpret_cast<uint8_t*>(dest), true);
    } else if (width == 9) {
        uint8_t* dest;
        result = p2::allocate_column(n, dest);
        geom::copy_bytes(values.data(), n, dest, false);
    } else {
        return stream::take_result(values);
    }
    stream::release64(values);
    return result;
}

std::vector<hierarchy::TypedSpan> result_columns(Table& data, int width, int kind) {
    std::vector<hierarchy::TypedSpan> columns;
    columns.reserve(data.size());
    for (size_t k = 0; k < data.size(); ++k) {
        const bool typed = kind == 2 || (kind == 0 && k < 2) || (kind == 1 && k > 0);
        columns.push_back(result_column(data[k], typed ? width : 64));
    }
    return columns;
}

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
    out.nonorthogonal.resize(count);
    out.a.resize(count); out.b.resize(count); out.c.resize(count); out.d.resize(count);
    struct LinearPart { double angle_degrees, magnification; bool mirror; };
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) if (!out.orthogonal[i]) {
        const size_t slot = static_cast<size_t>(offsets[i]);
        out.nonorthogonal[slot] = i;
        const auto entries = p5::transform::entries(LinearPart{
            angles[i], magnifications[i], static_cast<uint8_t>(mirrors[i]) != 0});
        out.a[slot] = entries[0]; out.b[slot] = entries[1];
        out.c[slot] = entries[2]; out.d[slot] = entries[3];
    }
    return out;
}

namespace generators_detail {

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

namespace {

std::array<I,2> delta(Point a,Point b) {return {I(a.x)-b.x,I(a.y)-b.y};}

bool near_parallel(std::array<I,2> a,std::array<I,2> b) {
    U v=magnitude(cross(a,b));
    return compare(product({v,v,25}),product({16,U(dot(a,a)),U(dot(b,b))}))<0;
}

}  // namespace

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

}  // namespace generators_detail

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

bool regular(std::span<const double> angles,std::span<const double> magnifications) {
    if(angles.size()!=magnifications.size())throw std::invalid_argument("variant columns must have equal lengths");
    int valid=1;
    #pragma omp parallel for reduction(&:valid) schedule(static)
    for(int64_t i=0;i<static_cast<int64_t>(angles.size());++i)
        valid &= magnifications[i]==1.0 && std::isfinite(angles[i]) && std::fmod(angles[i],90.0)==0.0;
    return valid;
}

bool quarter_turns(std::span<const double> angles) {
    int quarter=1;
    #pragma omp parallel for reduction(&:quarter) schedule(static)
    for(int64_t i=0;i<static_cast<int64_t>(angles.size());++i)
        quarter&=std::isfinite(angles[i]) && std::fmod(angles[i],90.0)==0.0;
    return quarter;
}

bool unmagnified(std::span<const double> magnifications) {
    int unit=1;
    #pragma omp parallel for reduction(&:unit) schedule(static)
    for(int64_t i=0;i<static_cast<int64_t>(magnifications.size());++i)unit&=magnifications[i]==1.0;
    return unit;
}

namespace generators_detail {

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

}  // namespace generators_detail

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

namespace generators_detail {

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

}  // namespace generators_detail

}  // namespace davinci::port::p1
