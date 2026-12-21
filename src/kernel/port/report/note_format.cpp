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
#include "port/report/note_format.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <utility>

#include "port/p8/notes.hpp"

namespace davinci::port::report {
namespace {

using I128 = __int128;

// The int128 limits (strict C++20 has no numeric_limits for __int128).
constexpr I128 kI128Max = static_cast<I128>((static_cast<unsigned __int128>(1) << 127) - 1);
constexpr I128 kI128Min = -kI128Max - 1;

constexpr int kMaxField = 999;
constexpr double kAbsent = std::numeric_limits<double>::quiet_NaN();

std::string at_character(size_t start) {
    return "notes_format: the placeholder at character " + std::to_string(start);
}

// A width or a precision: its digits, or -1 when there are none. The value stops
// growing past kMaxField so a long run of digits cannot overflow.
int read_number(const std::string& spec, size_t& i) {
    int value = -1;
    while (i < spec.size() && spec[i] >= '0' && spec[i] <= '9') {
        const int digit = spec[i] - '0';
        value = value < 0 ? digit : (value <= kMaxField ? value * 10 + digit : value);
        ++i;
    }
    return value;
}

bool is_flag(char c) {
    return c == '-' || c == '+' || c == ' ' || c == '#' || c == '0';
}

bool is_conversion(char c) {
    return c == 'd' || c == 'i' || c == 'f' || c == 'F' || c == 'e' || c == 'E' || c == 'g' || c == 'G'
           || c == 's';
}

bool is_integer(char c) {
    return c == 'd' || c == 'i';
}

// The C format of one numeric placeholder; '#' means nothing to an integer and is left out.
std::string c_format(const NotePlaceholder& p) {
    std::string f = "%";
    for (char c : p.flags)
        if (!(is_integer(p.conversion) && c == '#')) f.push_back(c);
    if (p.width >= 0) f += std::to_string(p.width);
    if (p.precision >= 0) f += "." + std::to_string(p.precision);
    f += is_integer(p.conversion) ? std::string("lld") : std::string(1, p.conversion);
    return f;
}

template <class Value>
void append_formatted(std::string& out, const std::string& format, Value value) {
    char small[64];
    const int length = std::snprintf(small, sizeof small, format.c_str(), value);
    if (length < 0) throw std::runtime_error("note formatting failed");
    if (static_cast<size_t>(length) < sizeof small) {
        out.append(small, static_cast<size_t>(length));
        return;
    }
    std::string large(static_cast<size_t>(length) + 1, '\0');
    std::snprintf(large.data(), large.size(), format.c_str(), value);
    out.append(large.data(), static_cast<size_t>(length));
}

// Text pads and truncates by code points, as Python's %s does; only '-' changes it.
void append_text(std::string& out, const NotePlaceholder& p, const std::string& value) {
    size_t end = value.size(), shown = 0;
    if (p.precision >= 0) {
        end = 0;
        while (end < value.size()) {
            if ((static_cast<unsigned char>(value[end]) & 0xC0) != 0x80) {
                if (shown == static_cast<size_t>(p.precision)) break;
                ++shown;
            }
            ++end;
        }
    } else {
        shown = static_cast<size_t>(std::count_if(value.begin(), value.end(), [](char c) {
            return (static_cast<unsigned char>(c) & 0xC0) != 0x80;
        }));
    }
    const size_t pad =
        p.width > 0 && static_cast<size_t>(p.width) > shown ? static_cast<size_t>(p.width) - shown : 0;
    const bool left = p.flags.find('-') != std::string::npos;
    if (!left) out.append(pad, ' ');
    out.append(value, 0, end);
    if (left) out.append(pad, ' ');
}

std::string shown_number(double value) {
    char text[64];
    std::snprintf(text, sizeof text, "%.17g", value);
    return text;
}

I128 mul(I128 a, I128 b, bool& bad) {
    I128 out = 0;
    if (__builtin_mul_overflow(a, b, &out)) bad = true;
    return out;
}

I128 add(I128 a, I128 b, bool& bad) {
    I128 out = 0;
    if (__builtin_add_overflow(a, b, &out)) bad = true;
    return out;
}

I128 sub(I128 a, I128 b, bool& bad) {
    I128 out = 0;
    if (__builtin_sub_overflow(a, b, &out)) bad = true;
    return out;
}

struct Point {
    I128 x, y;
};

int orientation(Point a, Point b, Point c, bool& bad) {
    const I128 turn = sub(mul(b.x - a.x, c.y - a.y, bad), mul(b.y - a.y, c.x - a.x, bad), bad);
    return (turn > 0) - (turn < 0);
}

bool within(Point a, Point p, Point b) {
    return std::min(a.x, b.x) <= p.x && p.x <= std::max(a.x, b.x) && std::min(a.y, b.y) <= p.y
           && p.y <= std::max(a.y, b.y);
}

// Do the two edges share a point (crossing, touching or overlapping)?
bool share_point(Point a1, Point a2, Point b1, Point b2, bool& bad) {
    const int o1 = orientation(a1, a2, b1, bad), o2 = orientation(a1, a2, b2, bad);
    const int o3 = orientation(b1, b2, a1, bad), o4 = orientation(b1, b2, a2, bad);
    if (o1 != o2 && o3 != o4) return true;
    return (o1 == 0 && within(a1, b1, a2)) || (o2 == 0 && within(a1, b2, a2)) || (o3 == 0 && within(b1, a1, b2))
           || (o4 == 0 && within(b1, a2, b2));
}

double root_of(I128 square) {
    return std::sqrt(static_cast<double>(square));
}

// The distance from p to the edge a-b, in dbu: the nearest end beyond either end of
// the edge, the perpendicular distance beside it.
double point_to_edge(Point p, Point a, Point b, bool& bad) {
    const I128 dx = b.x - a.x, dy = b.y - a.y, qx = p.x - a.x, qy = p.y - a.y;
    const I128 length2 = add(mul(dx, dx, bad), mul(dy, dy, bad), bad);
    const I128 to_a = add(mul(qx, qx, bad), mul(qy, qy, bad), bad);
    if (length2 == 0) return root_of(to_a);
    const I128 along = add(mul(qx, dx, bad), mul(qy, dy, bad), bad);
    if (along <= 0) return root_of(to_a);
    if (along >= length2) {
        const I128 rx = p.x - b.x, ry = p.y - b.y;
        return root_of(add(mul(rx, rx, bad), mul(ry, ry, bad), bad));
    }
    const I128 across = sub(mul(dx, qy, bad), mul(dy, qx, bad), bad);
    return static_cast<double>(across < 0 ? -across : across) / std::sqrt(static_cast<double>(length2));
}

std::vector<int64_t> written_positions(int64_t size, p8::Column rows, bool subset) {
    const int64_t n = subset ? rows.size : size;
    std::vector<int64_t> positions(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        const int64_t row = subset ? rows.integer(i) : i;
        if (row < 0 || row >= size) throw std::out_of_range("note row outside bounds");
        positions[static_cast<size_t>(i)] = row;
    }
    return positions;
}

// The bbox, and one shape measure, of one written row, in dbu (area in dbu squared).
struct RowMeasures {
    double box[4] = {kAbsent, kAbsent, kAbsent, kAbsent};
    double shape = kAbsent;
};

struct Bounds {
    I128 left = kI128Max, bottom = kI128Max;
    I128 right = kI128Min, top = kI128Min;
    void take(Point p) {
        left = std::min(left, p.x);
        bottom = std::min(bottom, p.y);
        right = std::max(right, p.x);
        top = std::max(top, p.y);
    }
    void into(RowMeasures& out) const {
        out.box[0] = static_cast<double>(left);
        out.box[1] = static_cast<double>(bottom);
        out.box[2] = static_cast<double>(right);
        out.box[3] = static_cast<double>(top);
    }
};

RowMeasures polygon_row(const std::vector<p8::Column>& c, int64_t first, int64_t end, bool area, bool& bad) {
    RowMeasures out;
    if (end <= first) return out;
    Bounds bounds;
    I128 twice = 0;
    for (int64_t v = first; v < end; ++v) {
        const int64_t w = v + 1 < end ? v + 1 : first;
        const Point p{c[0].integer(v), c[1].integer(v)};
        bounds.take(p);
        if (area)
            twice = add(twice, sub(mul(p.x, c[1].integer(w), bad), mul(c[0].integer(w), p.y, bad), bad), bad);
    }
    bounds.into(out);
    if (area) {
        if (twice == kI128Min) bad = true;
        out.shape = static_cast<double>(twice < 0 ? -twice : twice) / 2.0;
    }
    return out;
}

RowMeasures edge_row(const std::vector<p8::Column>& c, int64_t row, bool length, bool& bad) {
    RowMeasures out;
    const Point a{c[0].integer(row), c[1].integer(row)}, b{c[2].integer(row), c[3].integer(row)};
    Bounds bounds;
    bounds.take(a);
    bounds.take(b);
    bounds.into(out);
    if (length) {
        const I128 dx = b.x - a.x, dy = b.y - a.y;
        out.shape = root_of(add(mul(dx, dx, bad), mul(dy, dy, bad), bad));
    }
    return out;
}

RowMeasures pair_row(const std::vector<p8::Column>& c, int64_t row, bool distance, bool& bad) {
    RowMeasures out;
    Point p[4];
    Bounds bounds;
    for (int k = 0; k < 4; ++k) {
        p[k] = Point{c[2 * k].integer(row), c[2 * k + 1].integer(row)};
        bounds.take(p[k]);
    }
    bounds.into(out);
    if (distance) {
        if (share_point(p[0], p[1], p[2], p[3], bad)) {
            out.shape = 0.0;
        } else {
            const double first = std::min(point_to_edge(p[0], p[2], p[3], bad), point_to_edge(p[1], p[2], p[3], bad));
            const double second = std::min(point_to_edge(p[2], p[0], p[1], bad), point_to_edge(p[3], p[0], p[1], bad));
            out.shape = std::min(first, second);
        }
    }
    return out;
}

}  // namespace

NoteFormat parse_note_format(const std::string& spec) {
    NoteFormat out;
    std::string literal;
    size_t i = 0;
    const size_t n = spec.size();
    while (i < n) {
        if (spec[i] != '%') {
            literal.push_back(spec[i++]);
            continue;
        }
        if (i + 1 < n && spec[i + 1] == '%') {
            literal.push_back('%');
            i += 2;
            continue;
        }
        const size_t start = i++;
        if (i >= n || spec[i] != '(')
            throw std::invalid_argument(at_character(start)
                                        + " names no value -- every placeholder is %(name) and a conversion, "
                                          "e.g. %(ratio).3f");
        const size_t close = spec.find(')', i + 1);
        if (close == std::string::npos) throw std::invalid_argument(at_character(start) + " has no closing ')'");
        NotePlaceholder p;
        p.name = spec.substr(i + 1, close - i - 1);
        if (p.name.empty()) throw std::invalid_argument(at_character(start) + " names no value");
        if (p.name.find('(') != std::string::npos)
            throw std::invalid_argument(at_character(start) + ": a value's name holds no '('");
        i = close + 1;
        while (i < n && is_flag(spec[i])) p.flags.push_back(spec[i++]);
        if (i < n && spec[i] == '*')
            throw std::invalid_argument(at_character(start) + ": a width is a number, not '*'");
        p.width = read_number(spec, i);
        if (i < n && spec[i] == '.') {
            ++i;
            if (i < n && spec[i] == '*')
                throw std::invalid_argument(at_character(start) + ": a precision is a number, not '*'");
            p.precision = std::max(read_number(spec, i), 0);
        }
        while (i < n && (spec[i] == 'h' || spec[i] == 'l' || spec[i] == 'L')) ++i;
        if (i >= n)
            throw std::invalid_argument("notes_format: " + spec.substr(start) + ": the placeholder ends before its conversion");
        const char conversion = spec[i++];
        p.text = spec.substr(start, i - start);
        if (!is_conversion(conversion))
            throw std::invalid_argument("notes_format: " + p.text
                                        + ": the conversion is one of d, i, f, F, e, E, g, G and s");
        if (p.width > kMaxField || p.precision > kMaxField)
            throw std::invalid_argument("notes_format: " + p.text + ": a width or a precision is at most 999");
        p.conversion = conversion;
        out.literals.push_back(std::move(literal));
        literal.clear();
        out.placeholders.push_back(std::move(p));
    }
    out.literals.push_back(std::move(literal));
    return out;
}

void note_format_fields(const std::string& spec, std::vector<std::string>& names,
                        std::vector<std::string>& texts) {
    const NoteFormat format = parse_note_format(spec);
    names.clear();
    texts.clear();
    for (const auto& p : format.placeholders) {
        names.push_back(p.name);
        texts.push_back(p.text);
    }
}

std::vector<std::vector<double>> note_measures(int shape, const std::vector<int>& measures,
                                               const std::vector<p8::Column>& columns, int64_t size,
                                               p8::Column rows, bool subset, int64_t dbu) {
    static constexpr size_t kColumns[] = {4, 4, 8};
    static constexpr int kShapeMeasure[] = {Area, Length, Distance};
    if (shape < 0 || shape > 2) throw std::invalid_argument("unknown note geometry");
    if (columns.size() != kColumns[shape]) throw std::invalid_argument("note geometry columns do not match its kind");
    if (dbu <= 0) throw std::invalid_argument("a layout's dbu is positive");
    bool shaped = false;
    for (int m : measures) {
        if (m < Left || m > Distance || (m > Top && m != kShapeMeasure[shape]))
            throw std::invalid_argument("the note measure does not apply to the layer's kind");
        shaped = shaped || m > Top;
    }
    if (shape == 0) {
        if (columns[0].size != columns[1].size || columns[2].size != size || columns[3].size != size)
            throw std::invalid_argument("polygon note columns differ in length");
    } else if (std::any_of(columns.begin(), columns.end(), [&](const p8::Column& c) { return c.size != size; })) {
        throw std::invalid_argument("edge note columns differ in length");
    }
    const std::vector<int64_t> positions = written_positions(size, rows, subset);
    // A polygon row is its own run of the vertex columns: starts and sizes say where.
    std::vector<int64_t> first, end;
    if (shape == 0) {
        first.resize(positions.size());
        end.resize(positions.size());
        for (size_t i = 0; i < positions.size(); ++i) {
            const int64_t start = columns[2].integer(positions[i]), count = columns[3].integer(positions[i]);
            if (start < 0 || count < 0 || start > columns[0].size || count > columns[0].size - start)
                throw std::invalid_argument("polygon starts and sizes do not lie in the vertices");
            first[i] = start;
            end[i] = start + count;
        }
    }
    const auto n = static_cast<int64_t>(positions.size());
    std::vector<std::vector<double>> out(measures.size(), std::vector<double>(positions.size()));
    std::vector<uint8_t> overflowed(positions.size(), 0);
    const double unit = static_cast<double>(dbu);
    const double square = unit * unit;
    #pragma omp parallel for schedule(dynamic, 1024)
    for (int64_t i = 0; i < n; ++i) {
        const int64_t row = positions[static_cast<size_t>(i)];
        bool bad = false;
        const auto at = static_cast<size_t>(i);
        const RowMeasures got =
            shape == 0 ? polygon_row(columns, first[at], end[at], shaped, bad)
            : shape == 1 ? edge_row(columns, row, shaped, bad)
                         : pair_row(columns, row, shaped, bad);
        overflowed[static_cast<size_t>(i)] = bad;
        for (size_t m = 0; m < measures.size(); ++m) {
            const int which = measures[m];
            out[m][static_cast<size_t>(i)] = which <= Top ? got.box[which] / unit
                                             : which == Area ? got.shape / square
                                                             : got.shape / unit;
        }
    }
    const auto bad = std::find(overflowed.begin(), overflowed.end(), uint8_t{1});
    if (bad != overflowed.end())
        throw std::overflow_error("notes_format: the exact geometry of row "
                                  + std::to_string(positions[static_cast<size_t>(bad - overflowed.begin())])
                                  + " overflows 128-bit arithmetic");
    return out;
}

p8::Buffers format_notes(const std::string& spec, const std::vector<int>& sources,
                         const std::vector<size_t>& slots,
                         const std::vector<std::vector<double>>& numbers,
                         const std::vector<std::vector<std::string>>& text,
                         const std::vector<std::vector<uint8_t>>& present, int64_t size,
                         const std::vector<std::vector<double>>& measured, p8::Column rows,
                         bool subset) {
    const NoteFormat format = parse_note_format(spec);
    const size_t k = format.placeholders.size();
    if (sources.size() != k || slots.size() != k)
        throw std::invalid_argument("notes format sources do not match its placeholders");
    const std::vector<int64_t> positions = written_positions(size, rows, subset);
    const auto n = static_cast<int64_t>(positions.size());
    for (size_t j = 0; j < k; ++j) {
        const bool textual = format.placeholders[j].conversion == 's';
        if (textual != (sources[j] == TextProperty))
            throw std::invalid_argument("notes_format: " + format.placeholders[j].text
                                        + ": text takes s, a number d, i, f, F, e, E, g or G");
        switch (sources[j]) {
        case NumberProperty: {
            const auto& column = numbers.at(slots[j]);
            if (!column.empty() && column.size() != static_cast<size_t>(size))
                throw std::invalid_argument("a note property column differs in length from the layer");
            break;
        }
        case TextProperty: {
            const auto& column = text.at(slots[j]);
            if (!column.empty()
                && (column.size() != static_cast<size_t>(size) || present.at(slots[j]).size() != column.size()))
                throw std::invalid_argument("a note property column differs in length from the layer");
            break;
        }
        case Measured:
            if (measured.at(slots[j]).size() != positions.size())
                throw std::invalid_argument("note measures do not span the written rows");
            break;
        case RowPosition:
            break;
        default:
            throw std::invalid_argument("unknown note value source");
        }
    }
    const auto number = [&](size_t j, int64_t i) -> double {
        const auto at = static_cast<size_t>(i);
        switch (sources[j]) {
        case NumberProperty: {
            const auto& column = numbers[slots[j]];
            return column.empty() ? kAbsent : column[static_cast<size_t>(positions[at])];
        }
        case Measured:
            return measured[slots[j]][at];
        default:
            return static_cast<double>(positions[at]);
        }
    };
    const auto has_text = [&](size_t j, int64_t i) {
        const auto& column = text[slots[j]];
        return !column.empty() && present[slots[j]][static_cast<size_t>(positions[static_cast<size_t>(i)])] != 0;
    };
    std::vector<uint8_t> noted(positions.size(), 0);
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        bool all = true;
        for (size_t j = 0; j < k && all; ++j)
            all = sources[j] == TextProperty ? has_text(j, i) : !std::isnan(number(j, i));
        noted[static_cast<size_t>(i)] = all;
    }
    // An integer conversion writes the number's integer part; one no int64 holds is refused,
    // by its placeholder and row, before any line is written.
    for (size_t j = 0; j < k; ++j) {
        if (!is_integer(format.placeholders[j].conversion)) continue;
        for (int64_t i = 0; i < n; ++i) {
            if (!noted[static_cast<size_t>(i)]) continue;
            const double whole = std::trunc(number(j, i));
            if (!(whole >= -9223372036854775808.0 && whole < 9223372036854775808.0))
                throw std::overflow_error("notes_format: " + format.placeholders[j].text + ": row "
                                          + std::to_string(positions[static_cast<size_t>(i)]) + " holds "
                                          + shown_number(whole) + ", which no 64-bit integer holds");
        }
    }
    std::vector<std::string> formats(k);
    for (size_t j = 0; j < k; ++j)
        if (sources[j] != TextProperty) formats[j] = c_format(format.placeholders[j]);
    std::vector<std::string> lines(positions.size());
    std::atomic<bool> failed{false};
    #pragma omp parallel for schedule(dynamic, 1024)
    for (int64_t i = 0; i < n; ++i) {
        if (!noted[static_cast<size_t>(i)] || failed.load(std::memory_order_relaxed)) continue;
        try {
            std::string& line = lines[static_cast<size_t>(i)];
            line = format.literals[0];
            for (size_t j = 0; j < k; ++j) {
                const auto& p = format.placeholders[j];
                if (sources[j] == TextProperty)
                    append_text(line, p, text[slots[j]][static_cast<size_t>(positions[static_cast<size_t>(i)])]);
                else if (is_integer(p.conversion))
                    append_formatted(line, formats[j], static_cast<long long>(std::trunc(number(j, i))));
                else
                    append_formatted(line, formats[j], number(j, i));
                line += format.literals[j + 1];
            }
        } catch (...) {
            failed.store(true, std::memory_order_relaxed);
        }
    }
    if (failed.load()) throw std::bad_alloc();
    auto counts = std::make_shared<p8::Buffer>(n, p8::I64);
    std::vector<std::string> kept;
    kept.reserve(static_cast<size_t>(std::count(noted.begin(), noted.end(), uint8_t{1})));
    for (int64_t i = 0; i < n; ++i) {
        if (!noted[static_cast<size_t>(i)]) continue;
        kept.push_back(std::move(lines[static_cast<size_t>(i)]));
        counts->put(i, 1);
    }
    return p8::pack_encoded(kept, p8::Column{counts->data(), n, 8, p8::I64}, {}, false);
}

}  // namespace davinci::port::report
