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
#include "port/p8/notes.hpp"
#include <cmath>
#include <limits>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace davinci::port::p8 {
Buffers pack_encoded(const std::vector<std::string>& lines,Column counts,Column kinds,bool has_kinds) {
    auto item_off=offsets(counts);
    if(item_off->integer(counts.size)!=static_cast<int64_t>(lines.size())) throw std::invalid_argument("note counts do not span text");
    if(has_kinds && kinds.size!=static_cast<int64_t>(lines.size())) throw std::invalid_argument("note kinds do not span text");
    auto note_off=std::make_shared<Buffer>(lines.size()+1,U64);
    int64_t total=0;
    for(size_t i=0;i<lines.size();++i) {
        if(lines[i].size()>static_cast<uint64_t>(INT64_MAX-total)) throw std::overflow_error("note bytes overflow");
        total+=lines[i].size();note_off->put(i+1,total);
    }
    auto text=std::make_shared<Buffer>(total,U8);
    #pragma omp parallel for
    for(size_t i=0;i<lines.size();++i) {
        if(!lines[i].empty()) std::memcpy(static_cast<uint8_t*>(text->data())+note_off->integer(i),lines[i].data(),lines[i].size());
    }
    auto kind=has_kinds?convert(kinds,U8,{},false):sequence(lines.size(),U8,0,false);
    return {text,note_off,convert({item_off->data(),item_off->size,8,I64},U64,{},false),kind};
}
std::string escape_note_text(const std::string& text) {
    std::string out;
    for(unsigned char c:text) switch(c) {
    case '\x5c': out+="\x5c\x5c";break;
    case '\x27': out+="\x5c\x27";break;
    case '\t': out+="\x5ct";break;
    case '\n': out+="\x5cn";break;
    case '\r': out+="\x5cr";break;
    case '&':out+="&amp;";break;
    case '<':out+="&lt;";break;
    case '>':out+="&gt;";break;
    default:
        if(c<0x20 || c>=0x7f) {
            char octal[5];std::snprintf(octal,sizeof octal,"\\%03o",c);out+=octal;
        } else out+=static_cast<char>(c);
    }
    return out;
}
Buffers pack_note_rows(const std::vector<std::vector<std::string>>& items, Column rows, bool subset) {
    int64_t n = subset ? rows.size : static_cast<int64_t>(items.size());
    auto counts = std::make_shared<Buffer>(n, I64);
    std::vector<std::string> lines;
    for (int64_t i = 0; i < n; ++i) {
        int64_t row = subset ? rows.integer(i) : i;
        if (row < 0 || row >= static_cast<int64_t>(items.size()))
            throw std::out_of_range("note row outside bounds");
        counts->put(i, items[row].size());
        lines.insert(lines.end(), items[row].begin(), items[row].end());
    }
    return pack_encoded(lines, {counts->data(), n, 8, I64}, {}, false);
}
namespace {
long double note_real(const unsigned char* bytes, int type) {
    if (type == F64) {double value; std::memcpy(&value, bytes, 8); return value;}
    if (type == 10) {float value; std::memcpy(&value, bytes, 4); return value;}
    if (type == 12) {long double value; std::memcpy(&value, bytes, sizeof value); return value;}
    uint16_t half; std::memcpy(&half, bytes, 2);
    int exponent = (half >> 10) & 31, fraction = half & 1023;
    long double value = exponent == 31 ? (fraction ? std::numeric_limits<long double>::quiet_NaN()
                                                        : std::numeric_limits<long double>::infinity())
                        : exponent ? std::ldexp(static_cast<long double>(1024 + fraction), exponent - 25)
                                   : std::ldexp(static_cast<long double>(fraction), -24);
    return half & 0x8000 ? -value : value;
}
}
std::shared_ptr<Buffer> note_buffer(Column values, int type, const std::vector<int64_t>& shape,
                                    const std::vector<int64_t>& strides, int64_t width, bool swapped) {
    if (type != U8 && type != U64) throw std::invalid_argument("note buffers are uint8 or uint64");
    if (shape.size() != strides.size() || width < 1 || width > sizeof(long double))
        throw std::invalid_argument("invalid numeric note layout");
    auto out = std::make_shared<Buffer>(values.size, type);
    #pragma omp parallel for
    for (int64_t i = 0; i < values.size; ++i) {
        int64_t offset = 0, position = i;
        for (size_t axis = shape.size(); axis > 0; --axis) {
            offset += (position % shape[axis - 1]) * strides[axis - 1];
            position /= shape[axis - 1];
        }
        const auto* source = static_cast<const unsigned char*>(values.data) + offset;
        unsigned char bytes[sizeof(long double)] = {};
        for (int64_t k = 0; k < width; ++k) bytes[k] = source[swapped ? width - k - 1 : k];
        uint64_t value;
        if (values.type == U64) std::memcpy(&value, bytes, 8);
        else if (values.type == F64 || values.type >= 10) {
            long double number = note_real(bytes, values.type);
            if (type == U8) {
                long double remainder = std::isfinite(number) ? std::fmod(std::trunc(number), 256.0L) : 0;
                value = static_cast<uint64_t>(remainder < 0 ? remainder + 256 : remainder);
            } else if (number >= 18446744073709551616.0L) value = 0;
            else if (!std::isfinite(number) || number < -9223372036854775808.0L) value = uint64_t(1) << 63;
            else if (number < 0) value = static_cast<uint64_t>(static_cast<int64_t>(number));
            else value = static_cast<uint64_t>(number);
        } else value = static_cast<uint64_t>(Column{bytes,1,width,values.type}.integer(0));
        if (type == U8) static_cast<uint8_t*>(out->data())[i] = static_cast<uint8_t>(value);
        else std::memcpy(static_cast<unsigned char*>(out->data()) + 8 * i, &value, 8);
    }
    return out;
}

Buffers tagged_notes(const std::vector<std::string>& names,const std::vector<Column>& numbers,
                     const std::vector<std::vector<std::string>>& strings,
                     const std::vector<std::vector<uint8_t>>& present,
                     const std::vector<int>& kinds,int64_t count,Column rows,bool subset) {
    size_t cols=names.size();
    if(numbers.size()!=cols || strings.size()!=cols || present.size()!=cols || kinds.size()!=cols) throw std::invalid_argument("property column counts differ");
    for(size_t k=0;k<cols;++k) {
        if(kinds[k]==0 && numbers[k].size!=count) throw std::invalid_argument("numeric property length differs");
        if(kinds[k]!=0 && (strings[k].size()!=static_cast<size_t>(count) || present[k].size()!=static_cast<size_t>(count))) throw std::invalid_argument("string property length differs");
    }
    int64_t n=subset?rows.size:count;
    std::vector<std::string> lines;
    auto counts=sequence(n,I64,0,false);
    for(int64_t i=0;i<n;++i) {
        int64_t row=subset?rows.integer(i):i, added=0;
        if(row<0 || row>=count) throw std::out_of_range("property row outside bounds");
        for(size_t k=0;k<cols;++k) {
            std::string value;
            if(kinds[k]) {if(!present[k][row]) continue;value="text: '" + escape_note_text(strings[k][row]) + "'";}
            else {
                double v=numbers[k].real(row);if(std::isnan(v)) continue;
                char buf[128];std::snprintf(buf,sizeof buf,"float: %.12g",v);value=buf;
            }
            lines.push_back("[#"+names[k]+"] "+value);++added;
        }
        counts->put(i,added);
    }
    auto kind=sequence(lines.size(),U8,1,false);
    return pack_encoded(lines,{counts->data(),counts->size,8,I64},{kind->data(),kind->size,1,U8},true);
}
Buffers pack_selected(const std::vector<std::string>& lines,Column counts,Column kinds,bool has_kinds,Column rows,bool subset) {
    if(!subset) return pack_encoded(lines,counts,kinds,has_kinds);
    auto heads=offsets(counts);
    if(heads->integer(counts.size)!=static_cast<int64_t>(lines.size())) throw std::invalid_argument("note counts do not span text");
    if(has_kinds && kinds.size!=static_cast<int64_t>(lines.size())) throw std::invalid_argument("note kinds do not span text");
    auto selected=std::make_shared<Buffer>(rows.size,I64);
    std::vector<std::string> out;
    std::vector<uint8_t> tags;
    for(int64_t i=0;i<rows.size;++i) {
        auto row=rows.integer(i);
        if(row<0 || row>=counts.size) throw std::out_of_range("note row outside bounds");
        selected->put(i,counts.integer(row));
        for(auto k=heads->integer(row);k<heads->integer(row+1);++k) {
            out.push_back(lines[k]);if(has_kinds) tags.push_back(kinds.integer(k));
        }
    }
    return pack_encoded(out,{selected->data(),selected->size,8,I64},{tags.data(),static_cast<int64_t>(tags.size()),1,U8},has_kinds);
}
Buffers plain_notes(const std::vector<std::string>& values,const std::vector<uint8_t>& present,Column rows,bool subset) {
    if(values.size()!=present.size()) throw std::invalid_argument("note column lengths differ");
    int64_t n=subset?rows.size:values.size();
    auto counts=std::make_shared<Buffer>(n,I64);
    std::vector<std::string> lines;
    for(int64_t i=0;i<n;++i) {
        auto row=subset?rows.integer(i):i;
        if(row<0 || row>=static_cast<int64_t>(values.size())) throw std::out_of_range("note row outside bounds");
        if(present[row]) {lines.push_back(values[row]);counts->put(i,1);}
    }
    return pack_encoded(lines,{counts->data(),n,8,I64},{},false);
}
std::vector<std::string> select_strings(const std::vector<std::string>& values,Column rows) {
    std::vector<std::string> out;out.reserve(rows.size);
    for(int64_t i=0;i<rows.size;++i) {
        auto at=rows.integer(i);
        if(at<0 || at>=static_cast<int64_t>(values.size())) throw std::out_of_range("text row outside bounds");
        out.push_back(values[at]);
    }
    return out;
}
void gather_properties(const std::vector<std::vector<double>>& numbers,
                       const std::vector<std::vector<std::string>>& text,
                       const std::vector<std::vector<uint8_t>>& present,
                       int64_t size, Column rows,
                       std::vector<std::vector<double>>& out_numbers,
                       std::vector<std::vector<std::string>>& out_text,
                       std::vector<std::vector<uint8_t>>& out_present) {
    if (numbers.size() != text.size() || text.size() != present.size())
        throw std::invalid_argument("property column counts differ");
    for (int64_t i = 0; i < rows.size; ++i)
        if (rows.integer(i) < 0 || rows.integer(i) >= size)
            throw std::out_of_range("property row out of range");
    out_numbers.resize(numbers.size()); out_text.resize(text.size()); out_present.resize(present.size());
    // Allocate and validate before workers run so a failed allocation or a bad
    // carrier cannot throw through an OpenMP region.
    for (size_t k = 0; k < numbers.size(); ++k) {
        if ((!numbers[k].empty() && numbers[k].size() != static_cast<size_t>(size)) ||
            (!text[k].empty() && text[k].size() != static_cast<size_t>(size)) ||
            present[k].size() != text[k].size())
            throw std::invalid_argument("property column length differs");
        if (!numbers[k].empty()) out_numbers[k].resize(rows.size);
        if (!text[k].empty()) {
            out_text[k].resize(rows.size); out_present[k].resize(rows.size);
            for (int64_t i = 0; i < rows.size; ++i)
                out_text[k][i].resize(text[k][rows.integer(i)].size());
        }
    }
    for (size_t k = 0; k < numbers.size(); ++k) {
        #pragma omp parallel for
        for (int64_t i = 0; i < rows.size; ++i) {
            auto row = rows.integer(i);
            if (!numbers[k].empty()) out_numbers[k][i] = numbers[k][row];
            if (!text[k].empty()) {
                if (!text[k][row].empty())
                    std::memcpy(out_text[k][i].data(), text[k][row].data(), text[k][row].size());
                out_present[k][i] = present[k][row];
            }
        }
    }
}

}
