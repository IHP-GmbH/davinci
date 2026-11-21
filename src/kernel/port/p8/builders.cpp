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
#include "port/p8/builders.hpp"
#include "bridge/ring_tidy.hpp"
#include <algorithm>
#include <cstring>
#include <regex>
#include <stdexcept>

namespace davinci::port::p8 {
namespace {
std::string trim(std::string value) {
    auto first = value.find_first_not_of('0');
    return first == std::string::npos ? "0" : value.substr(first);
}
bool less(const std::string& a, const std::string& b) {
    return a.size() != b.size() ? a.size() < b.size() : a < b;
}
std::string subtract(std::string a, const std::string& b) {
    int borrow = 0;
    size_t j = b.size();
    for (size_t i = a.size(); i-- > 0;) {
        int value = a[i] - '0' - borrow - (j ? b[--j] - '0' : 0);
        borrow = value < 0;
        a[i] = '0' + value + 10 * borrow;
    }
    return trim(a);
}
std::string increment(std::string a) {
    for (size_t i = a.size(); i-- > 0;) {
        if (a[i] != '9') { ++a[i]; return a; }
        a[i] = '0';
    }
    return "1" + a;
}
std::string multiply(const std::string& a, const std::string& b) {
    std::vector<unsigned> digits(a.size() + b.size());
    for (size_t i = 0; i < a.size(); ++i) {
        unsigned carry = 0;
        for (size_t j = 0; j < b.size() || carry; ++j) {
            unsigned value = digits[i+j] + carry;
            if (j < b.size()) value += (a[a.size()-1-i]-'0') * (b[b.size()-1-j]-'0');
            digits[i+j] = value % 10;
            carry = value / 10;
        }
    }
    std::string out;
    for (auto i = digits.rbegin(); i != digits.rend(); ++i) out.push_back('0' + *i);
    return trim(out);
}
struct Decimal {
    std::string numerator, denominator = "1";
    bool negative = false;
};
Decimal parse(const std::string& text) {
    // Fraction's decimal grammar: underscores occur only between digits.
    static const std::string digits = "[0-9](?:_?[0-9])*";
    static const std::regex grammar("^\\s*([+-]?)((?:" + digits + ")?)(?:\\s*([/])\\s*(" + digits
        + ")|(?:\\.((?:" + digits + ")?))?(?:[eE]([+-]?" + digits + "))?)\\s*$");
    std::smatch match;
    if (!std::regex_match(text, match, grammar)) throw std::invalid_argument("invalid fraction");
    auto clean = [](std::string s) { s.erase(std::remove(s.begin(), s.end(), '_'), s.end()); return s; };
    std::string whole = clean(match[2]), fractional = clean(match[5]);
    if (whole.empty() && fractional.empty()) throw std::invalid_argument("invalid fraction");
    Decimal out;
    out.negative = match[1] == "-";
    out.numerator = trim(whole + fractional);
    if (match[3].matched) {
        if (whole.empty()) throw std::invalid_argument("invalid fraction");
        out.denominator = trim(clean(match[4]));
        if (out.denominator == "0") throw std::domain_error(std::string("Fraction(") + (out.negative && out.numerator != "0" ? "-" : "") + out.numerator + ", 0)");
    } else {
        const auto exponent = match[6].matched ? std::stoll(clean(match[6])) : 0;
        if (exponent >= 0 && static_cast<uint64_t>(exponent) >= fractional.size())
            out.numerator.append(static_cast<size_t>(exponent) - fractional.size(), '0');
        else {
            if (exponent < 0 && static_cast<uint64_t>(-(exponent + 1)) >= SIZE_MAX - fractional.size())
                throw std::length_error("distance exponent exceeds address space");
            out.denominator.append(fractional.size() - exponent, '0');
        }
    }
    return out;
}
template<class W> Buffers tidy(Column x, Column y, Column sizes, int threads) {
    auto vx = convert(x, x.type, {}, false), vy = convert(y, y.type, {}, false);
    auto counts = convert(sizes, I64, {}, false);
    auto* n = static_cast<const int64_t*>(counts->data());
    int64_t total = 0;
    for (int64_t i = 0; i < sizes.size; ++i) {
        if (n[i] < 0 || n[i] > x.size - total) throw std::invalid_argument("invalid ring size");
        total += n[i];
    }
    if (total != x.size) throw std::invalid_argument("ring sizes do not cover coordinates");
    std::vector<W> ox, oy;
    std::vector<int64_t> ns;
    bridge::tidy_rings(static_cast<const W*>(vx->data()), static_cast<const W*>(vy->data()),
        n, sizes.size, true, true, threads, ox, oy, ns);
    auto xx = std::make_shared<Buffer>(ox.size(), x.type);
    auto yy = std::make_shared<Buffer>(oy.size(), y.type);
    auto ss = std::make_shared<Buffer>(ns.size(), I64);
    if (!ox.empty()) {
        std::memcpy(xx->data(), ox.data(), ox.size() * sizeof(W));
        std::memcpy(yy->data(), oy.data(), oy.size() * sizeof(W));
    }
    if (!ns.empty()) std::memcpy(ss->data(), ns.data(), ns.size() * sizeof(int64_t));
    return {xx, yy, ss};
}
}
std::string length_dbu(const std::string& text, const std::string& dbu) {
    auto a = parse(text), b = parse(dbu);
    auto numerator = multiply(a.numerator, b.numerator);
    auto denominator = multiply(a.denominator, b.denominator);
    std::string quotient, remainder = "0";
    for (char digit : numerator) {
        remainder = trim(remainder + digit);
        unsigned q = 0;
        while (!less(remainder, denominator)) { remainder = subtract(remainder, denominator); ++q; }
        quotient.push_back('0' + q);
    }
    quotient = trim(quotient);
    if (!less(remainder, subtract(denominator, remainder))) quotient = increment(quotient);
    return ((a.negative != b.negative && quotient != "0") ? "-" : "") + quotient;
}
Buffers attributed_rows(Column sizes, Column variants, int64_t top, bool generated) {
    if (!generated && sizes.size != variants.size) throw std::invalid_argument("row attribution length differs");
    auto counts = std::make_shared<Buffer>(sizes.size, I64);
    auto owners = std::make_shared<Buffer>(sizes.size, I64);
    for (int64_t i = 0; i < sizes.size; ++i) {
        sizes.integer(i);
        if (!generated) variants.integer(i);
    }
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < sizes.size; ++i) {
        counts->put(i, sizes.integer(i));
        owners->put(i, generated ? top : variants.integer(i));
    }
    return {counts, owners};
}
Buffers generated_rows(Column x, Column y, Column sizes, Column ident, Column frames, int threads) {
    if (x.size != y.size || x.type != y.type || (x.type != I32 && x.type != I64))
        throw std::invalid_argument("coordinates must share int32 or int64");
    if (frames.size != sizes.size) throw std::invalid_argument("resolution frame length differs");
    // Validate before entering workers; integer() and put() cannot throw in the parallel pass.
    auto owners = convert(ident, U32, frames, true);
    auto out = x.type == I32 ? tidy<int32_t>(x, y, sizes, threads) : tidy<int64_t>(x, y, sizes, threads);
    Column count{out[2]->data(), out[2]->size, sizeof(int64_t), I64};
    out.push_back(convert(count, U32, {}, false));
    out.push_back(owners);
    return out;
}
}
