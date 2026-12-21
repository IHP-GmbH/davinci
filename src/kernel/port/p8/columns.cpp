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
#include "port/p8/columns.hpp"
#include "port/p4/pair_payload.hpp"
#include "port/stream/columns.hpp"
#include "machine/column_ops.hpp"
#include "checks/parallel.hpp"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <cmath>
#include <limits>
#include <numeric>
#include <queue>
#include <ranges>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <unistd.h>

namespace davinci::port::p8 {
ProbeWrite write_probe(int fd, int64_t bytes, int64_t block_size) {
    if (bytes < 0 || block_size <= 0) throw std::invalid_argument("invalid probe byte count or block size");
    std::vector<uint8_t> block(static_cast<size_t>(std::min(bytes, block_size)));
    #pragma omp parallel for
    for (size_t i = 0; i < block.size(); ++i) block[i] = static_cast<uint8_t>(i);
    const auto start = std::chrono::steady_clock::now();
    for (int64_t left = bytes; left > 0;) {
        const auto count = static_cast<size_t>(std::min(left, block_size));
        size_t at = 0;
        while (at < count) {
            const auto written = ::write(fd, block.data() + at, count - at);
            if (written < 0) {
                if (errno == EINTR) continue;
                return {0, errno};
            }
            if (written == 0) return {0, EIO};
            at += static_cast<size_t>(written);
        }
        left -= static_cast<int64_t>(count);
    }
    return {std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - start).count(), 0};
}
namespace {
size_t width(int t) {
    if(t==I8) return 1;
    if(t==I16 || t==U16) return 2;
    return t < I32 ? 1 : t < I64 ? 4 : 8;
}
template<class T> T read(const void* p) { T v; std::memcpy(&v, p, sizeof v); return v; }
std::shared_ptr<Buffer> make(int64_t n, int t = I64) { return std::make_shared<Buffer>(n,t); }
void same(Column a, Column b) {
    if (a.size != b.size) throw std::invalid_argument("column lengths differ");
}
void coordinates(Column x, Column y) {
    same(x,y);
    if((x.type!=I32 && x.type!=I64) || x.type!=y.type)
        throw std::invalid_argument("coordinates must share int32 or int64");
}
Column view(const Buffer& b) { return {b.words.data(),b.size,static_cast<int64_t>(width(b.type)),b.type}; }

template<class T>
hierarchy::TypedSpan span_of(const std::shared_ptr<Buffer>& buffer) {
    return hierarchy::TypedSpan::from_result<hierarchy::OwnerType::KernelColumn>(buffer,
        std::span(static_cast<T*>(buffer->data()), static_cast<size_t>(buffer->size)));
}
}

hierarchy::TypedSpan buffer_span(const std::shared_ptr<Buffer>& buffer) {
    switch (buffer->type) {
        case Bool: return span_of<bool>(buffer);
        case U8: return span_of<uint8_t>(buffer);
        case I32: return span_of<int32_t>(buffer);
        case U32: return span_of<uint32_t>(buffer);
        case I64: return span_of<int64_t>(buffer);
        case U64: return span_of<uint64_t>(buffer);
        case F64: return span_of<double>(buffer);
        case I8: return span_of<int8_t>(buffer);
        case I16: return span_of<int16_t>(buffer);
        case U16: return span_of<uint16_t>(buffer);
    }
    throw std::invalid_argument("expected a one-dimensional numeric column");
}

Column admitted_column(const hierarchy::CheckedView& view) {
    static constexpr Type types[] = {I32, I64, U8, Bool, U32, F64, U64, I8, I16, U16};
    return {view.data, static_cast<int64_t>(view.length),
            view.stride * static_cast<int64_t>(view.width), types[static_cast<size_t>(view.kind)]};
}

Column false_column(int64_t size) noexcept {
    static constexpr uint8_t zero = 0;
    return {&zero, size, 0, Bool};
}

Column buffer_column(const Buffer& buffer) { return view(buffer); }

std::shared_ptr<Buffer> native_byte_order(Column column) {
    auto result = make(column.size, column.type);
    // A same-width integer copy reverses the bytes of every word, including
    // the payload bits of float64 values and NaNs.
    const auto bytes = width(column.type);
    stream::StreamColumn input{static_cast<const unsigned char*>(column.data),
                               column.size, column.stride, bytes, false, true};
    input.copy_to(bytes, result->data());
    return result;
}

int64_t Column::integer(int64_t row) const {
    if(row < 0 || row >= size) throw std::out_of_range("column row outside bounds");
    const auto* p = static_cast<const uint8_t*>(data) + row * stride;
    switch(type) {
    case Bool: case U8: return read<uint8_t>(p);
    case I8: return read<int8_t>(p);
    case I16: return read<int16_t>(p);
    case U16: return read<uint16_t>(p);
    case I32: return read<int32_t>(p);
    case U32: return read<uint32_t>(p);
    case I64: return read<int64_t>(p);
    case U64: {
        auto v=read<uint64_t>(p);
        if(v>static_cast<uint64_t>(INT64_MAX)) throw std::overflow_error("integer exceeds int64");
        return static_cast<int64_t>(v);
    }
    default: throw std::invalid_argument("expected an integer column");
    }
}
double Column::real(int64_t row) const {
    if(row < 0 || row >= size) throw std::out_of_range("column row outside bounds");
    if(type==U64) return static_cast<double>(read<uint64_t>(static_cast<const uint8_t*>(data)+row*stride));
    if(type != F64) return static_cast<double>(integer(row));
    return read<double>(static_cast<const uint8_t*>(data)+row*stride);
}
Buffer::Buffer(int64_t n,int t):size(n),type(t) {
    if(n<0 || static_cast<uint64_t>(n)>SIZE_MAX/width(t)) throw std::overflow_error("buffer size overflow");
    auto bytes=static_cast<size_t>(n)*width(t);
    // A non-null address keeps even an empty exported buffer attached to its
    // native owner; array consumers otherwise allocate an empty array instead.
    words.resize(std::max<size_t>(1,bytes/8+(bytes%8!=0)));
}
int64_t Buffer::integer(int64_t row) const { return view(*this).integer(row); }
void Buffer::put(int64_t row,int64_t v) {
    auto* p=reinterpret_cast<uint8_t*>(words.data())+row*width(type);
    switch(type) {
    case Bool: *p=bool(v); break;
    case I8: if(v<INT8_MIN || v>INT8_MAX) throw std::overflow_error("integer exceeds int8"); {int8_t k=v;std::memcpy(p,&k,1);} break;
    case I16: if(v<INT16_MIN || v>INT16_MAX) throw std::overflow_error("integer exceeds int16"); {int16_t k=v;std::memcpy(p,&k,2);} break;
    case U16: if(v<0 || v>UINT16_MAX) throw std::overflow_error("integer exceeds uint16"); {uint16_t k=v;std::memcpy(p,&k,2);} break;
    case U8: if(v<0 || v>UINT8_MAX) throw std::overflow_error("integer exceeds uint8"); *p=v; break;
    case I32: if(v<INT32_MIN || v>INT32_MAX) throw std::overflow_error("coordinate does not fit int32"); {int32_t k=v; std::memcpy(p,&k,4);} break;
    case U32: if(v<0 || v>UINT32_MAX) throw std::overflow_error("integer does not fit uint32"); {uint32_t k=v; std::memcpy(p,&k,4);} break;
    default: if(type==U64 && v<0) throw std::overflow_error("negative unsigned value"); std::memcpy(p,&v,8);
    }
}
namespace {
std::atomic<int64_t> convert_team_count{0};
}  // namespace
int64_t convert_teams() { return convert_team_count.load(std::memory_order_relaxed); }
// A COLUMN COPY IS A TEAM'S WORK ONLY WHEN IT IS LONG, and then a team in
// proportion: one thread a kConvertGrain rows (checks::detail::threads_for,
// the engine's shared rule for a pass too small for a team). Most columns a
// command hands back are short or empty -- an empty check's edge columns, a
// few markers' coordinates -- and on GF180 caravel's comp table 945 of the
// 4,217 team regions a run opened were these copies (output / registered /
// the checks' answers), most of them of zero rows, where 1.2.0's numpy
// conversion opened none.
//
// THE GRAIN IS MEASURED (a stand-alone convert benchmark: this
// copy loop on a 12-thread team against one memcpy and a serial loop, 1e3 to
// 1e6 int64 rows, back to back and after a 2 ms pause, three repeats on the
// compute server, load ~23 of 48). Below 65,536 rows the serial copy wins
// every time (1,000 rows: memcpy 0.1-0.9 us; the team 7 us at best and
// 1.6-3.4 ms median in five of six cases -- a team waits for its slowest
// thread, and on a loaded machine one is always descheduled). At 65,536 the
// warm team ties (16-19 us vs 21.6); a full team won reliably only at 1e6
// rows (185-611 us warm vs 804-888 serial loop), and was erratic between.
// So the copy takes its first extra thread at 131,072 rows and all twelve
// from 786,432. Single-threaded, a same-type contiguous copy without a
// gather is one memcpy (equal to the loop up to 65,536 rows, faster to
// 131,072).
constexpr int64_t kConvertGrain = checks::detail::kTeamGrain;
std::shared_ptr<Buffer> convert(Column c,int type,Column rows,bool gather) {
    auto out=make(gather?rows.size:c.size,type);
    const int threads=checks::detail::threads_for(out->size,kConvertGrain,omp_get_max_threads());
    // Counted by the grain alone (a copy the loop below would give a second
    // thread), so the count does not depend on the threads this process has.
    if((type==c.type || type==F64) && out->size>=2*kConvertGrain)
        convert_team_count.fetch_add(1,std::memory_order_relaxed);
    if(!gather && type==c.type && c.stride==static_cast<int64_t>(width(type)) && threads==1) {
        if(out->size) std::memcpy(out->data(),c.data,static_cast<size_t>(out->size)*width(type));
        return out;
    }
    // Validate indices and widths before the parallel copy: exceptions must
    // never cross an OpenMP worker boundary.
    std::vector<int64_t> selected;
    if (gather && (type == c.type || type == F64)) selected.resize(out->size);
    for(int64_t i=0;i<out->size;++i) {
        auto r=gather?rows.integer(i):i;
        if(r<0 || r>=c.size) throw std::out_of_range("column row outside bounds");
        if (!selected.empty()) selected[i] = r;
        if(type!=c.type && type!=F64) out->put(i,c.integer(r));
    }
    if(type==c.type || type==F64) {
        #pragma omp parallel for num_threads(threads) if(threads>1)
        for(int64_t i=0;i<out->size;++i) {
            auto r=gather?selected[i]:i;
            auto* p=reinterpret_cast<uint8_t*>(out->data())+i*width(type);
            if(type==c.type) std::memcpy(p,static_cast<const uint8_t*>(c.data)+r*c.stride,width(type));
            else {double v=c.real(r); std::memcpy(p,&v,8);}
        }
    }
    return out;
}
void sequence(int64_t* rows, int64_t n) {
    std::iota(rows, rows + n, int64_t{0});
}
std::shared_ptr<Buffer> sequence(int64_t n,int type,int64_t value,bool increment) {
    auto out=make(n,type);
    if (type == I64 && increment && value == 0) {
        sequence(out->words.data(), n);
        return out;
    }
    if(increment && n && value>INT64_MAX-(n-1)) throw std::overflow_error("sequence overflow");
    // Width validation is sequential; writes over full columns are compiled.
    for(int64_t i=0;i<n;++i) {
        const auto v = value + (increment ? i : 0);
        if (type == F64) {
            const double real = static_cast<double>(v);
            std::memcpy(static_cast<char*>(out->data()) + 8 * i, &real, 8);
        } else out->put(i, v);
    }
    return out;
}
std::shared_ptr<Buffer> offsets(Column sizes) {
    auto out=make(sizes.size+1);
    int64_t total=0;
    for(int64_t i=0;i<sizes.size;++i) {
        auto n=sizes.integer(i);
        if(n<0) throw std::invalid_argument("negative polygon size");
        if(n>INT64_MAX-total) throw std::overflow_error("vertex count overflow");
        total+=n; out->put(i+1,total);
    }
    return out;
}
int64_t reduction(Column c,bool unique) {
    if(unique) {
        std::unordered_set<int64_t> seen;
        for(int64_t i=0;i<c.size;++i) seen.insert(c.integer(i));
        return seen.size();
    }
    __int128 total=0;
    for(int64_t i=0;i<c.size;++i) total+=c.integer(i);
    if(total>INT64_MAX || total<INT64_MIN) throw std::overflow_error("sum overflow");
    return static_cast<int64_t>(total);
}
bool fits(Column c,int type) {
    if(type==I64) return true;
    for(int64_t i=0;i<c.size;++i) if(c.integer(i)<INT32_MIN || c.integer(i)>INT32_MAX) return false;
    return true;
}
// The whole layer at once, as 1.2.0's layer facts were (layer.py `_facts_of_columns` and
// compute/common.py `ring_flags`): every edge's axis test in one pass and the off-axis edges
// counted per polygon (one SegmentedSum), then ONE lexicographic sort of every vertex by
// (polygon, x, y) -- equal neighbours in that order are a vertex a polygon visits twice, the
// cut of a stored hole. No per-polygon vector or sort.
//
// MEMORY, per vertex while it runs: the owner column (8 B) and the order (4 B; 8 B past 2^32
// vertices), plus 8 B for the off-axis flags (freed before the sort) and 16 B of widened
// coordinates only when they are not already int64 columns (int64 ones are sorted in place).
namespace {
// An int64 view of a coordinate column for ArgSort: in place when it is int64, else widened
// into `copy`. O(1) or O(n).
machine::math::KeyColumn key_of(Column c,std::vector<int64_t>& copy) {
    if (c.type == I64 && c.stride > 0 && c.stride % 8 == 0 &&
        reinterpret_cast<uintptr_t>(c.data) % alignof(int64_t) == 0)
        return {static_cast<const int64_t*>(c.data), c.stride / 8};
    copy.resize(c.size);
    #pragma omp parallel for schedule(static)
    for(int64_t i=0;i<c.size;++i) copy[i]=c.integer(i);
    return {copy.data(),1};
}
// Mark the polygons whose sorted neighbours repeat a vertex. O(n).
template<typename Index>
void mark_repeats(const Index* order,int64_t vertices,const std::vector<int64_t>& owner,
                  const machine::math::KeyColumn& kx,const machine::math::KeyColumn& ky,std::vector<uint8_t>& repeated) {
    #pragma omp parallel for schedule(static)
    for(int64_t i=0;i<vertices-1;++i) {
        const int64_t a=order[i], b=order[i+1];
        if(owner[a]==owner[b] && kx.data[a*kx.stride]==kx.data[b*kx.stride] && ky.data[a*ky.stride]==ky.data[b*ky.stride])
            std::atomic_ref<uint8_t>(repeated[owner[a]]).store(1,std::memory_order_relaxed);
    }
}
}  // namespace
Buffers polygon_facts(Column x,Column y,Column sizes) {
    coordinates(x,y); auto off=offsets(sizes);
    const int64_t n=sizes.size, vertices=x.size;
    if(off->integer(n)!=vertices) throw std::invalid_argument("polygon sizes do not span vertices");
    auto ortho=make(n,Bool), ring=make(n,Bool);
    std::vector<int64_t> start(n+1), owner(vertices);
    #pragma omp parallel for schedule(static)
    for(int64_t i=0;i<=n;++i) start[i]=off->integer(i);
    // The owning polygon of every vertex (each polygon writes its own range).
    #pragma omp parallel for schedule(dynamic,1024)
    for(int64_t i=0;i<n;++i) std::fill(owner.begin()+start[i],owner.begin()+start[i+1],i);
    machine::math::ColumnOps ops;
    std::vector<int64_t> bad;
    {
        std::vector<int64_t> off_axis(vertices);
        #pragma omp parallel for schedule(static)
        for(int64_t j=0;j<vertices;++j) {
            const auto p=owner[j];
            const auto k=j+1==start[p+1]?start[p]:j+1;
            off_axis[j]=x.integer(j)!=x.integer(k) && y.integer(j)!=y.integer(k);
        }
        bad=machine::math::row_totals(ops,start,off_axis);
    }
    std::vector<int64_t> wide_x, wide_y;
    const auto kx=key_of(x,wide_x), ky=key_of(y,wide_y);
    const std::vector<machine::math::KeyColumn> keys={{owner.data(),1},kx,ky};
    std::vector<uint8_t> repeated(n,0);
    if(vertices<=int64_t{UINT32_MAX}) {
        std::vector<uint32_t> order(vertices);
        ops.arg_sort(keys,vertices,order.data());
        mark_repeats(order.data(),vertices,owner,kx,ky,repeated);
    } else {
        std::vector<int64_t> order(vertices);
        ops.arg_sort(keys,vertices,order.data());
        mark_repeats(order.data(),vertices,owner,kx,ky,repeated);
    }
    #pragma omp parallel for schedule(static)
    for(int64_t i=0;i<n;++i) {ortho->put(i,bad[i]==0); ring->put(i,repeated[i]!=0);}
    return {ortho,ring};
}
Buffers gather_rings(Column x,Column y,Column sizes,Column rows) {
    coordinates(x,y); auto off=offsets(sizes);
    if(off->integer(sizes.size)!=x.size) throw std::invalid_argument("polygon sizes do not span vertices");
    auto counts=convert(sizes,I64,rows,true); auto dest=offsets(view(*counts));
    auto xx=make(dest->integer(rows.size),x.type), yy=make(xx->size,y.type);
    for(int64_t i=0;i<rows.size;++i) {
        auto r=rows.integer(i), lo=off->integer(r), at=dest->integer(i);
        for(int64_t j=0;j<counts->integer(i);++j) {xx->put(at+j,x.integer(lo+j)); yy->put(at+j,y.integer(lo+j));}
    }
    return {xx,yy,counts,dest};
}
Buffers local_boxes(Column x,Column y,Column sizes,Column variants,int64_t n) {
    same(sizes,variants); coordinates(x,y); auto off=offsets(sizes);
    if(off->integer(sizes.size)!=x.size) throw std::invalid_argument("polygon sizes do not span vertices");
    Buffers out={make(n,x.type),make(n,y.type),make(n,x.type),make(n,y.type),make(n,Bool)};
    const int64_t high=x.type==I32?INT32_MAX:INT64_MAX, low=x.type==I32?INT32_MIN:INT64_MIN;
    #pragma omp parallel for
    for(int64_t v=0;v<n;++v) {
        out[0]->put(v,high);out[1]->put(v,high);
        out[2]->put(v,low);out[3]->put(v,low);
    }
    for(int64_t i=0;i<sizes.size;++i) {
        auto v=variants.integer(i);
        if(v<0 || v>=n) throw std::out_of_range("variant outside bounds");
        for(auto j=off->integer(i);j<off->integer(i+1);++j) {
            auto xx=x.integer(j), yy=y.integer(j);
            bool has=out[4]->integer(v);
            out[0]->put(v,has?std::min(out[0]->integer(v),xx):xx);
            out[1]->put(v,has?std::min(out[1]->integer(v),yy):yy);
            out[2]->put(v,has?std::max(out[2]->integer(v),xx):xx);
            out[3]->put(v,has?std::max(out[3]->integer(v),yy):yy);
            out[4]->put(v,1);
        }
    }
    return out;
}
Buffers cell_box_seed(const std::vector<Column>& boxes,const std::vector<Column>& ct) {
    if(boxes.size()!=5 || ct.size()!=4) throw std::invalid_argument("invalid cell box schema");
    const int64_t cells=boxes[0].size, variants=ct[0].size;
    for(auto col:boxes) same(col,boxes[0]);
    for(auto col:ct) same(col,ct[0]);
    for(int64_t v=0;v<variants;++v)
        if(!std::isfinite(ct[1].real(v)) || std::fmod(ct[1].real(v),90)!=0 || ct[2].real(v)!=1) return {};
    auto info=matrix_info(ct[1],ct[2],ct[3],ct[0],cells);
    auto ident=info[4];
    if(variants>INT64_MAX-cells) throw std::overflow_error("cell box table overflow");
    const int64_t n=variants+cells;
    Buffers out={sequence(n,I64,INT64_MAX,false),sequence(n,I64,INT64_MAX,false),
                 sequence(n,I64,INT64_MIN,false),sequence(n,I64,INT64_MIN,false),
                 make(n,U8),ident,make(n),make(n),make(n),make(n),make(n)};
    const int cos[4]={1,0,-1,0},sin[4]={0,1,0,-1};
    for(int64_t v=0;v<n;++v) {
        out[6]->put(v,v<variants?ct[0].integer(v):v-variants);
        int q=v<variants?info[1]->integer(v):0, sign=v<variants && ct[3].integer(v)?-1:1;
        out[7]->put(v,cos[q]);out[8]->put(v,-sin[q]*sign);
        out[9]->put(v,sin[q]);out[10]->put(v,cos[q]*sign);
    }
    const auto seed = [&](int64_t c) {
        auto v = ident->integer(c);
        if (v < 0) { v = variants + c; ident->put(c, v); }
        if (!boxes[0].integer(c)) return;
        for (int k = 0; k < 4; ++k) out[k]->put(v, boxes[k + 1].integer(c));
        out[4]->put(v, 1);
    };
    // Foreign floats or large unsigned words can fail on their first active
    // cell. Keep that exception on the calling thread and preserve field order.
    if (std::ranges::any_of(boxes, [](Column col) { return col.type == F64 || col.type == U64; })) {
        std::ranges::for_each(std::views::iota(int64_t{0}, cells), seed);
    } else {
        #pragma omp parallel for
        for (int64_t c = 0; c < cells; ++c) seed(c);
    }
    return out;
}
Buffers graph_columns(Column cell,Column child,Column parent) {
    same(child,parent);
    return {convert(cell,I64,child,true),convert(cell,I64,parent,true)};
}
Buffers graph_info(Column child,Column parent,int64_t n,Column tops) {
    same(child,parent);
    std::vector<std::vector<int64_t>> children(n),parents(n);
    std::vector<int64_t> waiting(n);
    for(int64_t i=0;i<child.size;++i) {
        auto c=child.integer(i),p=parent.integer(i);
        if(c<0 || c>=n || p<0 || p>=n) throw std::out_of_range("cell outside graph");
        children[p].push_back(c); parents[c].push_back(p); ++waiting[p];
    }
    auto heights=make(n), depth=sequence(n,I64,-1,false), clipped=make(n,U8), reach=make(n,Bool);
    std::queue<int64_t> ready;
    for(int64_t i=0;i<n;++i) if(waiting[i]==0) ready.push(i);
    int64_t settled=0;
    while(!ready.empty()) {
        auto c=ready.front();ready.pop();++settled;
        for(auto p:parents[c]) {
            heights->put(p,std::max(heights->integer(p),heights->integer(c)+1));
            if(--waiting[p]==0) ready.push(p);
        }
    }
    std::vector<int64_t> cycle,top;
    for(int64_t i=0;i<n;++i) {waiting[i]=parents[i].size();if(parents[i].empty()) {top.push_back(i);ready.push(i);}}
    while(!ready.empty()) {
        auto p=ready.front();ready.pop();
        for(auto c:children[p]) --waiting[c];
        for(auto c:children[p]) if(waiting[c]==0) {ready.push(c);waiting[c]=-1;}
    }
    for(int64_t i=0;i<n;++i) if(waiting[i]>0) cycle.push_back(i);
    auto cycles=make(cycle.size()), topbuf=make(top.size());
    std::copy(cycle.begin(),cycle.end(),cycles->words.begin());
    std::copy(top.begin(),top.end(),topbuf->words.begin());
    for(int64_t i=0;i<tops.size;++i) {
        // Public top IDs are cast to int64 before lookup. An unsigned ID
        // above INT64_MAX and an unrepresentable float both lie outside the graph.
        int64_t t;
        if (tops.type == F64) {
            const double id = tops.real(i);
            t = (id >= -0x1p63 && id < 0x1p63) ? static_cast<int64_t>(id) : -1;
        } else if (tops.type == U64) {
            t = read<int64_t>(static_cast<const uint8_t*>(tops.data) + i * tops.stride);
        } else {
            const auto value = tops.integer(i);
            t = tops.type == Bool ? value != 0 : value;
        }
        if(t<0 || t>=n) throw std::out_of_range("top cell outside graph");
        depth->put(t,0);ready.push(t);
    }
    while(!ready.empty()) {
        auto p=ready.front();ready.pop();
        for(auto c:children[p]) if(depth->integer(c)<0) {depth->put(c,depth->integer(p)+1);ready.push(c);}
    }
    for(int64_t i=0;i<n;++i) {clipped->put(i,std::clamp<int64_t>(depth->integer(i),0,255));reach->put(i,depth->integer(i)>=0);}
    return {topbuf,cycles,depth,clipped,reach,heights};
}
std::shared_ptr<Buffer> scoped_rows(Column reach,Column cell,Column variant) {
    std::vector<int64_t> rows;
    for(int64_t i=0;i<variant.size;++i) if(reach.integer(cell.integer(variant.integer(i)))) rows.push_back(i);
    auto out=make(rows.size());std::copy(rows.begin(),rows.end(),out->words.begin());return out;
}
Buffers matrix_info(Column angle,Column mag,Column mirror,Column cell,int64_t n) {
    same(angle,mag);same(angle,mirror);same(angle,cell);
    auto ortho=make(angle.size,Bool), q=make(angle.size,U8), m=convert(mirror,Bool,{},false);
    auto ident=sequence(n,I64,-1,false);
    std::vector<int64_t> non;
    for(int64_t i=0;i<angle.size;++i) {
        double a=angle.real(i), g=mag.real(i);
        if(!std::isfinite(a) || !std::isfinite(g)) throw std::invalid_argument("nonfinite transform");
        auto quarter=static_cast<int64_t>(std::fmod(std::floor(a/90),4));
        q->put(i,(quarter+4)%4);
        bool o=std::fmod(a,90)==0 && g==1;
        ortho->put(i,o); if(!o) non.push_back(i);
        auto c=cell.integer(i);
        if(c<0 || c>=n) throw std::out_of_range("variant cell outside bounds");
        if(a==0 && g==1 && !mirror.integer(i)) ident->put(c,i);
    }
    auto nvid=make(non.size());std::copy(non.begin(),non.end(),nvid->words.begin());
    return {ortho,q,m,nvid,ident};
}
std::shared_ptr<Buffer> checked_rows(Column rows,int64_t size) {
    if(rows.type==Bool || rows.type==F64) throw std::invalid_argument("rows must be a one-dimensional integer index");
    auto out=convert(rows,I64,{},false);
    for(int64_t i=0;i<out->size;++i) {
        auto v=out->integer(i);
        if(v<0 || v>=size) throw std::out_of_range("rows must lie inside the layer");
        if(i && v<=out->integer(i-1)) throw std::invalid_argument("rows must be strictly ascending and unique");
    }
    return out;
}
std::shared_ptr<Buffer> top_rows(Column child,int64_t n) {
    std::vector<bool> referenced(n);
    for(int64_t i=0;i<child.size;++i) {
        auto c=child.integer(i);
        if(c<0 || c>=n) throw std::out_of_range("graph cell outside bounds");
        referenced[c]=true;
    }
    std::vector<int64_t> tops;
    for(int64_t i=0;i<n;++i) if(!referenced[i]) tops.push_back(i);
    auto out=make(tops.size());std::copy(tops.begin(),tops.end(),out->words.begin());return out;
}
int64_t maximum(Column col) {
    int64_t out=-1;
    for(int64_t i=0;i<col.size;++i) {auto v=col.integer(i);if(i==0 || v>out) out=v;}
    return out;
}
std::shared_ptr<Buffer> name_rows(const std::vector<std::string>& names,const std::string& wanted) {
    std::vector<int64_t> rows;
    for(size_t i=0;i<names.size();++i) if(names[i]==wanted) rows.push_back(i);
    auto out=make(rows.size());std::copy(rows.begin(),rows.end(),out->words.begin());return out;
}
static Buffers split_pair_rows(const std::vector<Column>& columns, Column symmetric, const Column* rows,
                               int side, bool gather) {
    if (columns.size() != 8) throw std::invalid_argument("pairs need eight columns");
    const auto first = columns.front();
    for (const auto column : columns) {
        same(first, column);
        if ((column.type != I32 && column.type != I64) || column.type != first.type)
            throw std::invalid_argument("pair coordinates must share int32 or int64");
    }
    same(first, symmetric);
    if (rows && !gather) same(first, *rows);
    if (side < 0 || side > 2) throw std::invalid_argument("invalid pair side");
    const int64_t n = rows ? rows->size : first.size;
    const auto label_at = [rows](int64_t i) { return rows ? rows->integer(i) : i; };
    for (int64_t i = 0; rows && i < n; ++i) {
        const auto row = label_at(i);
        if (gather && (row < 0 || row >= first.size))
            throw std::out_of_range("pair row out of range");
        symmetric.integer(gather ? row : i);
    }
    const int64_t mult = side == 2 ? 2 : 1;
    const auto count = n * mult;
    Buffers out = {make(count), make(count, first.type), make(count, first.type),
                   make(count, first.type), make(count, first.type)};
    // THE PAIR'S OWN ORDER (decision 349): first_edges / second_edges / to_edges hand the edges out as the pair
    // holds them -- a two-layer check's receiver edge first; a one-layer check's the edge KLayout 0.30.9's box
    // scanner reports first (checks/pipeline.cpp, one_polygon_order) -- symmetric or not, as KLayout's
    // first_edges does (no lesser / greater normalization).
    #pragma omp parallel for
    for (int64_t i = 0; i < n; ++i) {
        const auto label = label_at(i);
        const auto row = gather ? label : i;
        for (int j = 0; j < mult; ++j) {
            const int which = side == 2 ? j : side;
            const int base = which ? 4 : 0;
            const auto at = i * mult + j;
            out[0]->put(at, label);
            for (int k = 0; k < 4; ++k) out[k + 1]->put(at, columns[base + k].integer(row));
        }
    }
    return out;
}

Buffers split_pairs(const std::vector<Column>& columns, Column symmetric, Column rows, int side) {
    return split_pair_rows(columns, symmetric, &rows, side, false);
}

Buffers split_packed_pairs(const p4::PairPayload& pairs, int64_t size, int type,
                           const Column* rows, int side, bool gather) {
    const auto stride = static_cast<int64_t>(width(type));
    const auto* data = static_cast<const uint8_t*>(pairs.packed_data());
    if (size && !data) throw std::invalid_argument("expected packed pair coordinates");
    std::vector<Column> columns(8);
    for (size_t field = 0; field < columns.size(); ++field) {
        columns[field] = {size ? data + field * size * stride : nullptr, size, stride, type};
    }
    const Column flags = pairs.has_symmetric() ? Column{pairs.symmetry_data(), size, 1, Bool} : false_column(size);
    return split_pair_rows(columns, flags, rows, side, gather);
}

Buffers transform_points(Column x,Column y,double degrees,double mag,bool mirror,int64_t dx,int64_t dy) {
    same(x,y);
    if((x.type!=I32 && x.type!=I64) || x.type!=y.type) throw std::invalid_argument("coordinates must share int32 or int64");
    if(!std::isfinite(degrees) || !std::isfinite(mag) || mag<=0) throw std::invalid_argument("invalid transform");
    auto xx=make(x.size,x.type), yy=make(y.size,y.type);
    double turn=degrees/90;
    bool ortho=mag==1 && turn==std::floor(turn);
    int q=static_cast<int>(std::fmod(turn,4)+4)%4;
    double rad=degrees*(std::acos(-1.0)/180.0), ca=mag*std::cos(rad), sa=mag*std::sin(rad);
    int64_t low=x.type==I32?INT32_MIN:INT64_MIN, high=x.type==I32?INT32_MAX:INT64_MAX;
    auto check=[&](__int128 v) {if(v<low || v>high) throw std::overflow_error("transformed coordinate leaves run width");return static_cast<int64_t>(v);};
    // The checked pass also stages the output, so no worker can throw.
    for(int64_t i=0;i<x.size;++i) {
        __int128 a=x.integer(i),b=y.integer(i);
        if(ortho) {
            if(mirror) b=check(-b);
            __int128 tx=q==0?a:q==1?check(-b):q==2?check(-a):b;
            __int128 ty=q==0?b:q==1?a:q==2?check(-b):check(-a);
            xx->put(i,check(tx+dx));yy->put(i,check(ty+dy));
        } else {
            double a=x.integer(i), b=y.integer(i);if(mirror) b=-b;
            volatile double ax=ca*a, by=sa*b, ay=sa*a, bx=ca*b;
            double tx=std::round(ax-by), ty=std::round(ay+bx);
            if(!std::isfinite(tx) || !std::isfinite(ty) || tx < -0x1p63 || tx >= 0x1p63 || ty < -0x1p63 || ty >= 0x1p63)
                throw std::overflow_error("transformed coordinate leaves int64");
            xx->put(i,check(static_cast<__int128>(static_cast<int64_t>(tx))+dx));
            yy->put(i,check(static_cast<__int128>(static_cast<int64_t>(ty))+dy));
        }
    }
    return {xx,yy};
}
std::shared_ptr<Buffer> rounded_column(Column col,int type,bool up,Column has,bool masked) {
    if(masked) same(col,has);
    auto out=make(col.size,type);
    for(int64_t i=0;i<col.size;++i) {
        if(masked && !has.integer(i)) continue;
        if(col.type!=F64) {out->put(i,col.integer(i));continue;}
        double v=up?std::ceil(col.real(i)):std::floor(col.real(i));
        if(!std::isfinite(v) || v < -0x1p63 || v >= 0x1p63) throw std::overflow_error("box bound leaves int64");
        out->put(i,static_cast<int64_t>(v));
    }
    return out;
}
Buffers box_ring(const std::vector<int64_t>& c,int type) {
    if(c.empty()) return {make(0,type),make(0,type),make(0)};
    if(c.size()!=4) throw std::invalid_argument("box takes four corners");
    auto x=make(4,type),y=make(4,type),sizes=sequence(1,I64,4,false);
    bool reverse=c[2]>c[0] && c[3]>c[1];
    const int xi[4]={0,2,2,0}, yi[4]={1,1,3,3};
    for(int k=0;k<4;++k) {int j=reverse?3-k:k;x->put(k,c[xi[j]]);y->put(k,c[yi[j]]);}
    return {x,y,sizes};
}
bool equal_columns(Column a,Column b) {
    if(a.size!=b.size) return false;
    for(int64_t i=0;i<a.size;++i) if(a.integer(i)!=b.integer(i)) return false;
    return true;
}
std::shared_ptr<Buffer> numpy_take(Column column, Column rows, int type) {
    auto positions=make(rows.size,I64);
    for (int64_t i=0;i<rows.size;++i) {
        auto row=rows.integer(i);
        if (row < -column.size || row >= column.size)
            throw std::out_of_range("index " + std::to_string(row) +
                " is out of bounds for axis 0 with size " + std::to_string(column.size));
        positions->put(i,row<0?row+column.size:row);
    }
    return convert(column,type,view(*positions),true);
}
bool invariant(Column angle, Column mag, bool ortho, bool norot, bool unit) {
    // Match the preserved independent full-column predicates, including NaNs.
    for (int64_t i=0;i<angle.size;++i) {
        if (ortho && std::fmod(angle.real(i),90.0)!=0) return false;
        if (norot && std::fmod(angle.real(i),180.0)!=0) return false;
    }
    if (unit) for (int64_t i=0;i<mag.size;++i) if (mag.real(i)!=1.0) return false;
    return true;
}
bool inside_label_window(Column values, int64_t bound) {
    const auto rows = std::views::iota(int64_t{0}, values.size);
    return std::ranges::all_of(rows, [&](int64_t row) {
        const auto value = values.integer(row);
        return value >= -bound && value <= bound;
    });
}

int first_box_outside(const Buffers& boxes, int64_t bound) {
    // Sides are checked in column order, independent of which row failed.
    constexpr int vertex[] = {0, 1, 0, 2};
    for (int side = 0; side < 4; ++side) {
        Column col = view(*boxes[side / 2]);
        if (!col.size) continue;
        col.data = static_cast<const uint8_t*>(col.data) + vertex[side] * col.stride;
        col.size /= 4;
        col.stride *= 4;
        if (!inside_label_window(col, bound)) return side;
    }
    return -1;
}

Buffers point_boxes(Column x, Column y, int64_t left, int64_t bottom, int64_t right, int64_t top) {
    coordinates(x,y);
    if (x.size>INT64_MAX/4) throw std::overflow_error("box vertex count overflow");
    Buffers out={make(4*x.size,x.type),make(4*x.size,y.type),sequence(x.size,I64,4,false)};
    // Unsigned addition retains the original signed array wrap semantics.
    for (int64_t i=0;i<x.size;++i) {
        auto ax=static_cast<int64_t>(uint64_t(x.integer(i))+uint64_t(left));
        auto bx=static_cast<int64_t>(uint64_t(x.integer(i))+uint64_t(right));
        auto ay=static_cast<int64_t>(uint64_t(y.integer(i))+uint64_t(bottom));
        auto by=static_cast<int64_t>(uint64_t(y.integer(i))+uint64_t(top));
        out[0]->put(4*i,ax);out[0]->put(4*i+1,bx);out[0]->put(4*i+2,bx);out[0]->put(4*i+3,ax);
        out[1]->put(4*i,ay);out[1]->put(4*i+1,ay);out[1]->put(4*i+2,by);out[1]->put(4*i+3,by);
    }
    return out;
}
std::shared_ptr<Buffer> missing_column(int64_t size) {
    auto out=make(size,F64);
    const double nan=std::nan("");
    for (int64_t i=0;i<size;++i) std::memcpy(&out->words[i],&nan,sizeof(nan));
    return out;
}
Buffers implicit_edges(Column x,Column y,Column offsets,Column rows) {
    coordinates(x,y);
    if(!offsets.size || offsets.integer(0)!=0 || offsets.integer(offsets.size-1)!=x.size) throw std::invalid_argument("invalid polygon offsets");
    std::vector<int64_t> off(offsets.size);
    for(int64_t i=0;i<offsets.size;++i) off[i]=offsets.integer(i);
    if(!std::is_sorted(off.begin(),off.end())) throw std::invalid_argument("polygon offsets not sorted");
    Buffers out={make(rows.size),make(rows.size,x.type),make(rows.size,y.type),make(rows.size,x.type),make(rows.size,y.type)};
    for(int64_t i=0;i<rows.size;++i) {
        auto dest=rows.integer(i);
        if(dest<0 || dest>=x.size) throw std::invalid_argument("implicit edge row outside its ultimate owner");
        auto poly=std::upper_bound(off.begin()+1,off.end(),dest)-off.begin()-1;
        auto src=dest==off[poly]?off[poly+1]-1:dest-1;
        out[0]->put(i,poly);out[1]->put(i,x.integer(src));out[2]->put(i,y.integer(src));
        out[3]->put(i,x.integer(dest));out[4]->put(i,y.integer(dest));
    }
    return out;
}
std::shared_ptr<Buffer> zip_points(Column x,Column y) {
    coordinates(x,y);
    if(x.size>INT64_MAX/2) throw std::overflow_error("point count overflow");
    auto out=make(x.size*2,x.type);
    #pragma omp parallel for
    for(int64_t i=0;i<x.size;++i) {out->put(2*i,x.integer(i));out->put(2*i+1,y.integer(i));}
    return out;
}
Buffers dense_entries(const std::vector<Column>& entries,Column q,Column mirror,Column ortho) {
    if(entries.size()!=4) throw std::invalid_argument("matrix needs four columns");
    same(q,mirror);same(q,ortho);
    bool all=true;
    for(int64_t i=0;i<q.size;++i) if(!ortho.integer(i)) all=false;
    Buffers out={make(q.size,all?I64:F64),make(q.size,all?I64:F64),make(q.size,all?I64:F64),make(q.size,all?I64:F64)};
    const int cos[4]={1,0,-1,0},sin[4]={0,1,0,-1};
    for(int64_t i=0;i<q.size;++i) {
        int quarter=q.integer(i), sign=mirror.integer(i)?-1:1;
        if(quarter<0 || quarter>3) throw std::out_of_range("quarter code outside bounds");
        int64_t exact[4]={cos[quarter],-sin[quarter]*sign,sin[quarter],cos[quarter]*sign};
        for(size_t k=0;k<4;++k) {
            if(all) out[k]->put(i,exact[k]);
            else {
                double value=ortho.integer(i)?exact[k]:entries[k].real(i);
                std::memcpy(static_cast<uint8_t*>(out[k]->data())+i*8,&value,8);
            }
        }
    }
    return out;
}
Buffers reverse_rings(Column x,Column y,Column sizes) {
    coordinates(x,y);auto off=offsets(sizes);
    if(off->integer(sizes.size)!=x.size) throw std::invalid_argument("polygon sizes do not span vertices");
    auto xx=make(x.size,x.type),yy=make(y.size,y.type);
    #pragma omp parallel for
    for(int64_t r=0;r<sizes.size;++r) {
        auto lo=off->integer(r),hi=off->integer(r+1);
        for(auto at=lo;at<hi;++at) {
            auto src=hi-1-(at-lo);xx->put(at,x.integer(src));yy->put(at,y.integer(src));
        }
    }
    return {xx,yy};
}
std::shared_ptr<Buffer> area_weights(const std::vector<Column>& c,int64_t n,int64_t top) {
    // level, variant magnification; single parent/child/variant;
    // array parent/child/variant/columns/rows. Array sites remain symbolic.
    if(c.size()!=10 || c[0].size!=n || top<0 || top>=n)
        throw std::invalid_argument("invalid area-weight plan");
    same(c[2],c[3]);same(c[2],c[4]);
    same(c[5],c[6]);same(c[5],c[7]);same(c[5],c[8]);same(c[5],c[9]);
    auto out=make(n,F64);
    auto get=[&](int64_t i) {if(i<0 || i>=n) throw std::out_of_range("area-weight cell outside plan");return view(*out).real(i);};
    auto put=[&](int64_t i,double value) {
        if(i<0 || i>=n) throw std::out_of_range("area-weight cell outside plan");
        if(!std::isfinite(value)) throw std::overflow_error("area weight is not finite");
        std::memcpy(static_cast<uint8_t*>(out->data())+i*8,&value,8);
    };
    put(top,1);
    auto height=maximum(c[0]);
    for(int64_t lv=0;lv<=height;++lv) {
        for(int kind=0;kind<2;++kind) {
            int parent=kind?5:2,child=kind?6:3,variant=kind?7:4;
            for(int64_t row=0;row<c[parent].size;++row) {
                auto p=c[parent].integer(row),target=c[child].integer(row);
                if(c[0].integer(p)!=lv) continue;
                double mag=c[1].real(c[variant].integer(row));
                volatile double squared=mag*mag;
                volatile double contribution=get(p)*squared;
                if(kind) {
                    __int128 sites=static_cast<__int128>(c[8].integer(row))*c[9].integer(row);
                    if(sites<0 || sites>INT64_MAX) throw std::overflow_error("array count exceeds int64");
                    contribution=contribution*static_cast<int64_t>(sites);
                }
                put(target,get(target)+contribution);
            }
        }
    }
    return out;
}
std::shared_ptr<Buffer> stable_order(Column keys) {
    std::vector<int64_t> values(keys.size), order(keys.size);
    for(int64_t i=0;i<keys.size;++i) values[i]=keys.integer(i);
    std::iota(order.begin(),order.end(),0);
    std::stable_sort(order.begin(),order.end(),[&](auto a,auto b){return values[a]<values[b];});
    auto out=make(keys.size);
    for(int64_t i=0;i<keys.size;++i) out->put(i,order[i]);
    return out;
}
std::vector<int64_t> union_boxes(const std::vector<std::vector<int64_t>>& boxes) {
    for (const auto& box : boxes)
        if (!box.empty() && box.size() != 4) throw std::invalid_argument("box needs four coordinates");
    int64_t x0 = INT64_MAX, y0 = INT64_MAX, x1 = INT64_MIN, y1 = INT64_MIN;
    int occupied = 0;
    #pragma omp parallel for reduction(min:x0,y0) reduction(max:x1,y1) reduction(|:occupied)
    for (size_t i = 0; i < boxes.size(); ++i) {
        const auto& b = boxes[i];
        if (b.empty()) continue;
        occupied = 1;
        x0 = std::min(x0, b[0]); y0 = std::min(y0, b[1]);
        x1 = std::max(x1, b[2]); y1 = std::max(y1, b[3]);
    }
    return occupied ? std::vector<int64_t>{x0,y0,x1,y1} : std::vector<int64_t>{};
}

}
