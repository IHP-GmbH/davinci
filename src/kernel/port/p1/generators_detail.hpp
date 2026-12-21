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

// What the parts of generators.cpp share: the types, constants and small helpers more
// than one part reads (moved here unchanged), and the declarations of the larger helpers one part
// defines for another. Parts: generators.cpp, generators_frames.cpp.
// Internal to those sources; nothing else includes this.

#pragma once

#include "port/p1/generators.hpp"
#include "port/geom/geometry_columns.hpp"
#include "port/p2/clip_columns.hpp"
#include "port/p2/owned_column.hpp"
#include "port/p5/transforms.hpp"
#include "port/stream/result_column.hpp"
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

namespace generators_detail {}
using namespace generators_detail;

namespace generators_detail {

inline std::array<Words, 3> ring_view(const Table& input) {
    return {input[0], input[1], input[2]};
}

inline Table copy_table(TableView input) {
    Table result(input.size());
    std::transform(input.begin(), input.end(), result.begin(), [](auto column) {
        return Column(column.begin(), column.end());
    });
    return result;
}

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

inline int64_t checked(I v) {
    if (v < std::numeric_limits<int64_t>::min() || v > std::numeric_limits<int64_t>::max())
        throw std::overflow_error("generated coordinate leaves int64");
    return static_cast<int64_t>(v);
}

inline int64_t rounded(I n, I d) {
    if (d <= 0) throw std::invalid_argument("positive denominator required");
    return checked(n < 0 ? -((-2*n+d)/(2*d)) : (2*n+d)/(2*d));
}

inline U root(U v) {
    U r=0, bit=U(1)<<126;
    while (bit>v) bit>>=2;
    while (bit) {
        if (v>=r+bit) {v-=r+bit;r=(r>>1)+bit;}
        else {r>>=1;}
        bit>>=2;
    }
    return r;
}

template<class Columns>
Column offsets(const Columns& in) {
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

inline Table gather_rows(TableView in, const Column& rows, const Column& off) {
    Column target(rows.size()+1,0); Table out(3);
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

template<class Columns>
void equal(const Columns& in, size_t n) {
    if (in.size()<n) throw std::invalid_argument("missing columns");
    for (const auto& c:in) if(c.size()!=in[0].size())
        throw std::invalid_argument("columns must have equal lengths");
}

Table boxes(const Table& b, const Column& args);

void transform(Column& x,Column& y,const Column& a,const std::vector<double>& v);

using Product = std::array<uint32_t, 16>;

inline Product product(std::initializer_list<U> factors) {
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

inline int compare(Product a,Product b) {
    for(size_t i=a.size();i-->0;)if(a[i]!=b[i])return a[i]<b[i]?-1:1;
    return 0;
}

inline U magnitude(I a) {return U(a<0?-a:a);}

// The exact integer square root of `length2` when it has one (axis-parallel edges, 3-4-5 and the like), else
// 0: the floating root, corrected to the exact floor, then squared back. One per edge.
inline int64_t exact_root(U length2) {
    if (length2 == 0) return 0;
    U r = static_cast<U>(std::sqrt(static_cast<long double>(length2)));
    while (r > 0 && r * r > length2) --r;
    while ((r + 1) * (r + 1) <= length2) ++r;
    if (r * r != length2 || r > U(std::numeric_limits<int64_t>::max())) return 0;
    return static_cast<int64_t>(r);
}

inline int64_t unit_offset(I numerator,U length2) {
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

inline I cross(std::array<I,2> a,std::array<I,2> b) {return a[0]*b[1]-a[1]*b[0];}

inline I dot(std::array<I,2> a,std::array<I,2> b) {return a[0]*b[0]+a[1]*b[1];}

Contour smooth_one(const Contour& original,int64_t d,bool keep_hv);

Contour smoothing_normal_form(Contour ring);

Contour round_one(Contour points,int64_t inner,int64_t outer,int64_t count);

}  // namespace generators_detail

}  // namespace davinci::port::p1
