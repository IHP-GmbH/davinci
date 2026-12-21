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

#include "port/p6/notes.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <exception>
#include <stdexcept>
namespace davinci::port::p6 {
namespace {
using Int=__int128;
Int absval(Int n) { return n<0?-n:n; }
Int gcd(Int a,Int b) { a=absval(a); b=absval(b); while (b) { Int t=a%b; a=b;b=t; } return a; }
Int mul(Int a,Int b) { Int c; if (__builtin_mul_overflow(a,b,&c))
    throw std::overflow_error("density note rational exceeds integer range"); return c; }
Int add(Int a,Int b) { Int c; if (__builtin_add_overflow(a,b,&c))
    throw std::overflow_error("density note rational exceeds integer range"); return c; }
struct Rational {
    Int n,d;
    Rational(Int a=0,Int b=1):n(a),d(b) {
        if (d==0) throw std::invalid_argument("zero density note denominator");
        if (d<0) { n=-n;d=-d; }
        Int g=gcd(n,d); n/=g;d/=g;
    }
    Rational operator*(const Rational& b) const {
        Int g=gcd(n,b.d),h=gcd(b.n,d); return {mul(n/g,b.n/h),mul(d/h,b.d/g)};
    }
    Rational operator/(const Rational& b) const { return *this*Rational(b.d,b.n); }
    Rational operator-(const Rational& b) const {
        Int g=gcd(d,b.d); return {add(mul(n,b.d/g),-mul(b.n,d/g)),mul(d,b.d/g)};
    }
    bool operator<(const Rational& b) const {
        Int g=gcd(d,b.d); return mul(n,b.d/g)<mul(b.n,d/g);
    }
    bool operator==(const Rational& b) const { return n==b.n && d==b.d; }
};
Rational decimal(std::string s) {
    bool neg=!s.empty() && s[0]=='-'; if (neg || (!s.empty() && s[0]=='+')) s.erase(0,1);
    int exponent=0; auto e=s.find_first_of("eE");
    if (e!=std::string::npos) { exponent=std::stoi(s.substr(e+1));s.resize(e); }
    auto dot=s.find('.'); if (dot!=std::string::npos) { exponent-=s.size()-dot-1;s.erase(dot,1); }
    Int n=0,d=1; for (char c:s) {
        if (c<'0'||c>'9') throw std::invalid_argument("density notes need finite numbers");
        n=add(mul(n,10),c-'0');
    }
    if (std::abs(exponent)>37) throw std::overflow_error("density note decimal exceeds integer range");
    while (exponent>0) { n=mul(n,10);--exponent; } while (exponent<0) { d=mul(d,10);++exponent; }
    return {neg?-n:n,d};
}
Rational decimal(double v) {
    char b[64]; auto r=std::to_chars(b,b+64,v); return decimal(std::string(b,r.ptr));
}
std::string integer(Int n) {
    if (n==0) return "0";
    std::string s; while (n) { s.push_back('0'+n%10);n/=10; }
    std::reverse(s.begin(),s.end());return s;
}
std::string format(const Rational& v) {
    Rational a=v*Rational(1000); Int n=absval(a.n),q=n/a.d,r=n%a.d;
    if (r>a.d-r || (r==a.d-r && q%2)) ++q;
    std::string tail=integer(q%1000); tail=std::string(3-tail.size(),'0')+tail;
    return (a.n<0 && q?"-":"")+integer(q/1000)+"."+tail;
}
std::string floating(double v) {
    int n=std::snprintf(nullptr,0,"%.3f",v); std::string out(n,' ');
    std::snprintf(out.data(),out.size()+1,"%.3f",v);return out;
}
}
namespace {
std::string trim_integer(std::string s) {
    auto start=s.find_first_not_of('0'); return start==std::string::npos?"0":s.substr(start);
}
bool less_integer(const std::string& a,const std::string& b) {
    return a.size()!=b.size()?a.size()<b.size():a<b;
}
std::string subtract_integer(std::string a,const std::string& b) {
    int borrow=0; size_t j=b.size();
    for (size_t i=a.size();i-->0;) {
        int v=a[i]-'0'-borrow-(j?b[--j]-'0':0);
        borrow=v<0; if (borrow) v+=10; a[i]='0'+v;
    }
    return trim_integer(a);
}
std::string increment_integer(std::string a) {
    for (size_t i=a.size();i-->0;) { if (a[i]!='9') { ++a[i];return a; } a[i]='0'; }
    return "1"+a;
}
}
std::string fixed3(const std::string& numerator,const std::string& denominator) {
    // Interface Fractions can exceed coordinate widths. Decimal long division
    // keeps their half-even rendering exact without a new library dependency.
    std::string n=numerator,d=denominator;
    bool negative=(!n.empty() && n[0]=='-')!=(!d.empty() && d[0]=='-');
    if (!n.empty() && (n[0]=='-' || n[0]=='+')) n.erase(0,1);
    if (!d.empty() && (d[0]=='-' || d[0]=='+')) d.erase(0,1);
    n=trim_integer(n)+"000"; d=trim_integer(d);
    if (d=="0") throw std::invalid_argument("zero density note denominator");
    std::string q,r="0";
    for (char c:n) {
        if (c<'0' || c>'9') throw std::invalid_argument("density note fraction needs integers");
        r=trim_integer(r+c); int digit=0;
        while (!less_integer(r,d)) { r=subtract_integer(r,d);++digit; }
        q.push_back('0'+digit);
    }
    q=trim_integer(q);
    // Compare 2*r with d as r versus d-r, so no machine integer is involved.
    std::string rest=subtract_integer(d,r);
    if (less_integer(rest,r) || (rest==r && (q.back()-'0')%2)) q=increment_integer(q);
    if (q=="0") negative=false;
    if (q.size()<4) q=std::string(4-q.size(),'0')+q;
    return (negative?"-":"")+q.substr(0,q.size()-3)+"."+q.substr(q.size()-3);
}
std::vector<int64_t> polygon_boxes(p5::ColumnView rings, p5::ColumnView vertices,
    p5::ColumnView x, p5::ColumnView y, int64_t count) {
    if (count && static_cast<size_t>(count) >= rings.size())
        throw std::out_of_range("density polygon ring offset out of range");
    const size_t length = std::min(x.size(), y.size());
    std::vector<int64_t> out(count*4);
    bool invalid = false;
#pragma omp parallel for schedule(static) reduction(||:invalid)
    for (int64_t k=0;k<count;++k) {
        const auto first = static_cast<size_t>(rings[k]), last = static_cast<size_t>(rings[k+1]);
        if (first >= vertices.size() || last >= vertices.size()) {
            invalid = true;
            continue;
        }
        const int64_t begin = vertices[first], end = vertices[last];
        if (begin < end && (begin < 0 || static_cast<size_t>(end) > length)) {
            invalid = true;
            continue;
        }
        int64_t lx=0,ly=0,hx=0,hy=0;
        if (begin < end) {
            lx = hx = x[begin];
            ly = hy = y[begin];
            for (int64_t j = begin + 1; j < end; ++j) {
                const auto xx = x[j], yy = y[j];
                lx = std::min(lx, xx); hx = std::max(hx, xx);
                ly = std::min(ly, yy); hy = std::max(hy, yy);
            }
        }
        out[k]=lx;out[count+k]=ly;out[2*count+k]=hx;out[3*count+k]=hy;
    }
    if (invalid) throw std::out_of_range("density polygon offset out of range");
    return out;
}
std::vector<std::string> local_notes(const double* nums,const double* dens,
    const double* los,const double* his,const double* modes,
    const int64_t* x1,const int64_t* y1,const int64_t* x2,const int64_t* y2,int64_t count,int64_t dbu) {
    if (dbu<=0) throw std::invalid_argument("density notes need positive dbu");
    std::vector<std::string> out(count*8);
    std::exception_ptr error;
    int64_t first_bad = count;
#pragma omp parallel for schedule(static)
    for (int64_t k=0;k<count;++k) {
        try {
        Rational n=decimal(nums[k]),d=decimal(dens[k]),lo=decimal(los[k])/Rational(1000000);
        Rational hi=decimal(his[k])/Rational(1000000),ratio=d.n?n/d:Rational(0);
        bool inverse=modes[k]==1,open_lo=lo==Rational(0),open_hi=hi==Rational(1);
        bool min_hi=!inverse && open_lo && !open_hi,max_lo=!inverse && open_hi && !open_lo;
        bool nearer=!(hi-ratio<ratio-lo);
        bool minimum=(inverse && ratio<lo) || min_hi || (!inverse && open_lo && open_hi)
                   || (!inverse && !open_lo && !open_hi && nearer);
        Rational limit=min_hi?hi:(max_lo?lo:(minimum?lo:hi));
        Rational gap=minimum?limit-ratio:ratio-limit; if (gap.n<0) gap=Rational(0);
        Rational unit=Rational(2)*Rational(dbu)*Rational(dbu),window=d/unit;
        const std::string mode=minimum?"min":"max",side=minimum?"below":"above";
        out[8*k]="Local Density Window Violation";
        out[8*k+1]="window_bbox_um    : ("+format(Rational(x1[k],dbu))+","+format(Rational(y1[k],dbu))+") - ("
            +format(Rational(x2[k],dbu))+","+format(Rational(y2[k],dbu))+")";
        out[8*k+2]="window_area_um2   : "+format(window);
        out[8*k+3]="layer_area_um2    : "+format(n/unit);
        out[8*k+4]="ratio_percent     : "+format(ratio*Rational(100));
        out[8*k+5]="limit_percent     : "+format(limit*Rational(100))+" ("+mode+")";
        out[8*k+6]="gap_percent       : "+format(gap*Rational(100))+" ("+side+" limit)";
        out[8*k+7]="area_gap_um2      : "+format(gap*window);
        } catch (...) {
#pragma omp critical(davinci_p6_notes_error)
            if (k < first_bad) {
                first_bad = k;
                error = std::current_exception();
            }
        }
    }
    if (error) std::rethrow_exception(error);
    return out;
}
std::vector<std::string> global_notes(double x1,double y1,double x2,double y2,
    double chip,double layer,double ratio,double limit,bool minimum) {
    double gap=std::max(minimum?limit-ratio:ratio-limit,0.0);
    const std::string mode=minimum?"min":"max",side=minimum?"below":"above";
    return {"Global Density Violation",
        "chip_bbox_um      : ("+floating(x1)+","+floating(y1)+") - ("+floating(x2)+","+floating(y2)+")",
        "chip_area_um2     : "+floating(chip),"layer_area_um2    : "+floating(layer),
        "ratio_percent     : "+floating(ratio*100),"limit_percent     : "+floating(limit*100)+" ("+mode+")",
        "gap_percent       : "+floating(gap*100)+" ("+side+" limit)","area_gap_um2      : "+floating(gap*chip)};
}
}
