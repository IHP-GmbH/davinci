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
#include "port/p8/calibration.hpp"
#include <algorithm>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace davinci::port::p8 {
namespace {
// Only integer operations used by the former policy are required. A small
// hexadecimal integer keeps them exact without an optional library or a size
// limit on public integer arguments. Nibbles are least significant first.
class Integer {
    std::string digits;
    bool negative = false;
    bool zero() const { return digits.size() == 1 && digits[0] == 0; }
    void normalize() {
        while (digits.size() > 1 && digits.back() == 0) digits.pop_back();
        if (zero()) negative = false;
    }
    static int magnitude(const Integer& a, const Integer& b) {
        if (a.digits.size() != b.digits.size()) return a.digits.size() < b.digits.size() ? -1 : 1;
        for (size_t i = a.digits.size(); i-- > 0;)
            if (a.digits[i] != b.digits[i]) return a.digits[i] < b.digits[i] ? -1 : 1;
        return 0;
    }
public:
    explicit Integer(const std::string& text = "0") {
        size_t start = !text.empty() && (text[0] == '-' || text[0] == '+') ? 1 : 0;
        negative = !text.empty() && text[0] == '-';
        if (start == text.size()) throw std::invalid_argument("invalid calibration integer");
        for (size_t i = text.size(); i-- > start;) {
            const auto digit = std::string_view("0123456789abcdef").find(text[i]);
            if (digit == std::string::npos) throw std::invalid_argument("invalid calibration integer");
            digits.push_back(static_cast<char>(digit));
        }
        normalize();
    }
    std::string str() const {
        std::string text = negative ? "-" : "";
        text.reserve(text.size() + digits.size());
        for (auto at = digits.rbegin(); at != digits.rend(); ++at)
            text.push_back("0123456789abcdef"[static_cast<unsigned char>(*at)]);
        return text;
    }
    bool operator<(const Integer& b) const {
        if (negative != b.negative) return negative;
        const int order = magnitude(*this, b);
        return negative ? order > 0 : order < 0;
    }
    Integer operator-() const {
        Integer out = *this;
        if (!zero()) out.negative = !negative;
        return out;
    }
    Integer operator+(const Integer& b) const {
        Integer out;
        out.digits.clear();
        if (negative == b.negative) {
            int carry = 0;
            for (size_t i = 0; i < std::max(digits.size(), b.digits.size()) || carry; ++i) {
                int sum = carry + (i < digits.size() ? digits[i] : 0)
                    + (i < b.digits.size() ? b.digits[i] : 0);
                out.digits.push_back(sum % 16);
                carry = sum / 16;
            }
            out.negative = negative;
        } else {
            const bool smaller = magnitude(*this, b) < 0;
            const auto& large = smaller ? b : *this;
            const auto& small = smaller ? *this : b;
            int borrow = 0;
            for (size_t i = 0; i < large.digits.size(); ++i) {
                int difference = large.digits[i] - borrow
                    - (i < small.digits.size() ? small.digits[i] : 0);
                borrow = difference < 0;
                out.digits.push_back(difference + borrow * 16);
            }
            out.negative = large.negative;
        }
        out.normalize();
        return out;
    }
    Integer operator*(const Integer& b) const {
        Integer out;
        out.digits.assign(digits.size() + b.digits.size(), 0);
        for (size_t i = 0; i < digits.size(); ++i) {
            int carry = 0;
            for (size_t j = 0; j < b.digits.size() || carry; ++j) {
                const int value = out.digits[i + j] + carry
                    + digits[i] * (j < b.digits.size() ? b.digits[j] : 0);
                out.digits[i + j] = value % 16;
                carry = value / 16;
            }
        }
        out.negative = negative != b.negative;
        out.normalize();
        return out;
    }
    // Python's floor division, with a strictly positive denominator.
    Integer floor_divide(Integer denominator) const {
        if (denominator.negative || denominator.zero())
            throw std::invalid_argument("calibration denominator must be positive");
        Integer quotient, remainder;
        quotient.digits.assign(digits.size(), 0);
        for (size_t i = digits.size(); i-- > 0;) {
            remainder.digits.insert(remainder.digits.begin(), digits[i]);
            remainder.normalize();
            while (magnitude(remainder, denominator) >= 0) {
                remainder = remainder + -denominator;
                ++quotient.digits[i];
            }
        }
        quotient.normalize();
        if (negative && !remainder.zero()) quotient = quotient + Integer("1");
        quotient.negative = negative;
        quotient.normalize();
        return quotient;
    }
};
}

std::vector<std::string> calibration_widths(const std::string& cap) {
    const Integer limit(cap);
    Integer width("1");
    if (limit < width) throw std::invalid_argument("LYRDB thread cap must be positive");
    std::vector<std::string> result;
    while (width < limit) {
        result.push_back(width.str());
        width = width + width;
    }
    result.push_back(limit.str());
    return result;
}

std::vector<std::vector<size_t>> calibration_orders(size_t count) {
    std::vector<size_t> forward(count);
    std::iota(forward.begin(), forward.end(), size_t(0));
    std::vector<size_t> reverse(forward.rbegin(), forward.rend());
    return {forward, reverse, reverse, forward};
}

std::string calibration_median(const std::vector<std::string>& values) {
    if (values.empty()) throw std::out_of_range("list index out of range");
    std::vector<Integer> ordered;
    ordered.reserve(values.size());
    for (const auto& value : values) ordered.emplace_back(value);
    std::sort(ordered.begin(), ordered.end());
    const auto middle = ordered.size() / 2;
    return ordered.size() % 2 ? ordered[middle].str()
        : (ordered[middle - 1] + ordered[middle]).floor_divide(Integer("2")).str();
}

std::string calibration_select(const std::vector<std::string>& widths,
    const std::vector<std::string>& times, const std::string& bytes,
    bool durable, const std::string& rate, const std::string& tolerance) {
    if (widths.size() != times.size()) throw std::invalid_argument("calibration column lengths differ");
    if (widths.empty()) return {};
    const Integer storage = durable
        ? (Integer(bytes) * Integer("3b9aca00")).floor_divide(std::max(Integer("1"), Integer(rate)))
        : Integer();
    std::vector<Integer> totals;
    totals.reserve(times.size());
    for (const auto& elapsed : times) totals.push_back(Integer(elapsed) + storage);
    const Integer best = *std::min_element(totals.begin(), totals.end());
    const Integer ceiling = best * (Integer("64") + Integer(tolerance));
    bool found = false;
    Integer chosen;
    for (size_t i = 0; i < widths.size(); ++i) {
        if (ceiling < totals[i] * Integer("64")) continue;
        const Integer width(widths[i]);
        if (!found || width < chosen) chosen = width;
        found = true;
    }
    if (!found) return {};
    return chosen.str();
}

std::string calibration_availability(const std::vector<std::string>& counts) {
    if (counts.empty()) throw std::invalid_argument("CPU counts must not be empty");
    Integer available(counts.front());
    for (const auto& count : counts) available = std::min(available, Integer(count));
    return std::max(Integer("1"), available).str();
}

std::string calibration_cap(const std::string& available, const std::string& threads,
    const std::string& runtime) {
    const Integer request(threads), runtime_limit = std::max(Integer("1"), Integer(runtime));
    const Integer requested = request.str() == "0" ? runtime_limit : request;
    return std::max(Integer("1"), std::min({Integer(available), requested, runtime_limit})).str();
}

std::string calibration_required(const std::string& bytes, const std::string& reserve) {
    const Integer size(bytes);
    return (size + std::max(Integer(reserve), size * Integer("4"))).str();
}

std::string calibration_rate(const std::string& bytes, const std::string& write_ns,
    const std::string& sync_ns) {
    return (Integer(bytes) * Integer("3b9aca00")).floor_divide(
        std::max(Integer("1"), Integer(write_ns) + Integer(sync_ns))).str();
}

FormatMeasurements calibration_measure(const std::vector<int64_t>& widths,
    int64_t items, FormatProbe probe, void* context) {
    if (widths.empty()) throw std::out_of_range("tuple index out of range");
    FormatMeasurements out;
    std::map<int64_t, size_t> slots;
    for (const auto width : widths) {
        if (slots.count(width)) continue;
        slots[width] = out.widths.size();
        out.widths.push_back(width);
        out.samples.emplace_back();
    }
    int64_t elapsed = 0;
    if (probe(context, widths.front(), std::min<int64_t>(items, 1024), &elapsed, &out.bytes)) return out;
    for (const auto& order : calibration_orders(widths.size())) {
        for (const auto at : order) {
            if (probe(context, widths[at], items, &elapsed, &out.bytes)) return out;
            out.samples[slots.at(widths[at])].push_back(elapsed);
        }
    }
    out.medians.resize(out.widths.size());
    // Each candidate owns one contiguous sample column. Keep the public
    // sample order intact while independently reducing columns in C++.
    auto sorted_samples = out.samples;
    #pragma omp parallel for
    for (size_t i = 0; i < out.widths.size(); ++i) {
        auto& sorted = sorted_samples[i];
        std::sort(sorted.begin(), sorted.end());
        const size_t middle = sorted.size() / 2;
        const __int128 sum = static_cast<__int128>(sorted[middle - 1]) + sorted[middle];
        out.medians[i] = static_cast<int64_t>(sum >= 0 ? sum / 2 : (sum - 1) / 2);
    }
    out.ok = true;
    return out;
}
}
