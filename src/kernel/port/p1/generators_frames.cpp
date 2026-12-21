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

bool any_mirrored(std::span<const int64_t> mirrors) {
    int found=0;
    #pragma omp parallel for reduction(|:found) schedule(static)
    for(int64_t i=0;i<static_cast<int64_t>(mirrors.size());++i)found|=mirrors[i]!=0;
    return found;
}

bool simple_rings(TableView rings) {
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

bool generator_commutes(TableView p,const std::vector<double>& angles,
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

Table corner_frames(uint32_t key,TableView input,const Column& frames,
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

Table generator_frames(uint32_t key,TableView input,const Column& frames,
                       const Column& identities,int op,const Column& args) {
    const Column source_offsets = offsets(input);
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
        Table local=gather_rows(input,rows[i],source_offsets);
        if(op==6) {
            auto result=curved_columns(key,ring_view(local),op,args);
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
            answers[i]=rings(std::array<Words, 3>{stream.x,stream.y,stream.sizes},1,args,{});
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

Table select(TableView in,const Column& rows) {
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

Table gather(TableView in, const Column& rows) {
    return gather_rows(in, rows, offsets(in));
}

std::unique_ptr<api::PolygonSet> hulls(api::PolygonSet& in) { return in.hulls(); }

std::unique_ptr<api::PolygonSet> curved(api::PolygonSet& in,uint32_t key,int op,const Column& args) {
    bridge::RingStream stream;bridge::hull_and_hole_rings_from_polygon_set(in,stream);
    Table data={stream.x,stream.y,stream.sizes};Column off=offsets(data);
    for(size_t r=0;r<data[2].size();++r)for(int k=0;k<2;++k)
        // The alternating smoothing sweep starts at the contour's first
        // vertex. Change winding while retaining that starting vertex.
        std::reverse(data[k].begin()+off[r]+1,data[k].begin()+off[r+1]);
    Table out=rings(ring_view(data),op,args,{});off=offsets(out);
    for(size_t r=0;r<out[2].size();++r)for(int k=0;k<2;++k)
        std::reverse(out[k].begin()+off[r],out[k].begin()+off[r+1]);
    return bridge::polygon_set_from_spans(key,out[0].data(),out[1].data(),
        out[2].data(),out[2].size(),out[0].size(),true);
}

std::unique_ptr<api::PolygonSet> curved_columns(uint32_t key,TableView in,int op,const Column& args) {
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

Table stored_columns(InputTable& input, bool pairs) {
    const auto& columns = input.columns();
    const size_t count = pairs ? 9 : columns.size();
    if (count > columns.size())
        throw std::invalid_argument("edge-pair columns must have equal lengths");
    if (count && !std::all_of(columns.begin(), columns.begin() + count, [&](auto field) {
            return field.size() == columns.front().size();
        }))
        throw std::invalid_argument(pairs ? "edge-pair columns must have equal lengths" :
                                            "metadata columns must have equal lengths");
    auto out = input.take();
    out.resize(count);
    return out;
}

void IsolatedStream::coordinate(stream::StreamColumn input, bool x, bool narrow) {
    auto& words = x ? x_ : y_;
    words.assign(input, narrow ? sizeof(int32_t) : sizeof(int64_t));
    if (input.width == 8 && input.is_unsigned && input.count) {
        const auto* first = static_cast<const int64_t*>(words.data());
        if (*std::min_element(first, first + input.count) < 0)
            throw std::overflow_error("coordinate exceeds int64");
    }
    if (x) {
        vertices_ = input.count;
        narrow_ = narrow;
    } else if (vertices_ != input.count) {
        throw std::invalid_argument("isolated frames: x and y must share one length and width");
    }
}

connectivity::RingSpan IsolatedStream::finish(stream::StreamColumn sizes) {
    stream::fill64(sizes_, sizes);
    if (!stream::tiles({sizes_.data(), sizes.count}, vertices_, vertices_))
        throw std::invalid_argument("isolated frames: ring sizes do not cover the vertices");
    return {x_.data(), y_.data(), !narrow_, sizes_.data(), sizes_.size(), static_cast<size_t>(vertices_)};
}

bool isolated(const connectivity::RingSpan* images, const connectivity::RingSpan& stored,
              std::span<const int64_t> row_variant, std::span<const int64_t> variant_cell,
              std::span<const int64_t> cell_identity, int threads) {
    if (row_variant.size() != stored.rings)
        throw std::invalid_argument("isolated frames: one variant per stored row");
    if (images)
        return isolated_frames(*images, stored, row_variant.data(), variant_cell.data(), variant_cell.size(),
                               cell_identity.data(), cell_identity.size(), threads);
    return isolated_cell_rows(stored, row_variant.data(), variant_cell.data(), variant_cell.size(),
                              cell_identity.data(), cell_identity.size(), threads);
}

Table generate_rings(InputTable& input, int op, const Column& args, const std::vector<double>& values) {
    if (op != 0) return rings(input.columns(), op, args, values);
    offsets(input.columns());
    return input.take();
}

Table generate_edges(InputTable& input, int op, const Column& args, const std::vector<double>& values) {
    if (op != 0) return edges(input.columns(), op, args, values);
    equal(input.columns(), 5);
    return input.take();
}

std::unique_ptr<api::PolygonSet> region(uint32_t key, TableView input,
                                        bool merge, bool spans, bool clockwise) {
    offsets(input);
    const auto x = input[0], y = input[1], sizes = input[2];
    if (spans)
        return bridge::polygon_set_from_spans(key, x.data(), y.data(), sizes.data(), sizes.size(),
                                              x.size(), clockwise, nullptr);
    return bridge::polygon_set_from_rings(key, x.data(), y.data(), sizes.data(), sizes.size(), merge);
}

hierarchy::TypedSpan vertices(TableView input, bool narrow) {
    if (input.empty() || (input.size() < 2 && !input[0].empty()) ||
        (input.size() > 1 && input[1].size() < input[0].size()))
        throw std::invalid_argument("ring columns must have equal lengths");
    const auto x = input[0], y = x.empty() ? x : input[1].first(x.size());
    if (x.size() > Column().max_size() / 2) throw std::length_error("point count overflow");
    if (narrow) {
        if (!geom::fits_i32(x.data(), x.size()) || !geom::fits_i32(y.data(), y.size()))
            throw std::overflow_error("generated coordinate leaves the run's 32-bit width");
        int32_t* out;
        auto result = p2::allocate_column(2 * x.size(), out);
        #pragma omp simd
        for (size_t i = 0; i < x.size(); ++i) { out[2*i] = x[i]; out[2*i+1] = y[i]; }
        return result;
    }
    const auto words = [](auto col) {
        return p8::Column{col.data(), static_cast<int64_t>(col.size()), sizeof(int64_t), p8::I64};
    };
    return p8::buffer_span(p8::zip_points(words(x), words(y)));
}

Table pairs(TableView in,const Column& rows,int side) {
    bool selected=side>=2; side%=2;
    equal(in,9); size_t n=selected?rows.size():in[0].size(); Table out(5);
    for(auto& c:out)c.resize(n);
    parallel_rows(n,[&](size_t i) {
        auto r=selected?rows[i]:static_cast<int64_t>(i);
        if(r<0||static_cast<size_t>(r)>=in[0].size())throw std::out_of_range("pair row out of range");
        // the pair's own order, symmetric or not: the side the pair holds (decision 349; port/p8 split_pair_rows)
        int k=side?4:0;
        out[0][i]=r;
        for(int j=0;j<4;++j)out[j+1][i]=in[k+j][r];
    });
    return out;
}

Table edges(TableView in,int op,const Column& args,const std::vector<double>& values) {
    equal(in,5); size_t n=in[0].size();
    if(op==0)return copy_table(in);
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
    Table out=copy_table(in);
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

Table rings(TableView in,int op,const Column& args,const std::vector<double>& values) {
    Column off=offsets(in);size_t n=in[2].size();
    if(op==0)return copy_table(in);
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
    if(op==3) {
        Table out=copy_table(in);
        transform(out[0],out[1],args,values);
        if(args[0])for(size_t r=0;r<n;++r)for(int k=0;k<2;++k)
            std::reverse(out[k].begin()+off[r],out[k].begin()+off[r+1]);
        return out;
    }
    if(op==4) {
        Table out=copy_table(in);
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

}  // namespace davinci::port::p1
