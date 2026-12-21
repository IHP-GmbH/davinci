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
#include "port/p5/antenna.hpp"
#include "port/p5/graph_columns.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <omp.h>

namespace davinci::port::p5 {
void NetGroups::append(ColumnView values) {
    Column& group = groups_.back();
    group.insert(group.end(), values.begin(), values.end());
    count_input_bytes(values.size() * sizeof(int64_t));
}

namespace {
// Only signed addition, multiplication and comparison are needed after
// clearing the rule's rational denominators. Base 10^9 keeps every digit
// product and carry inside uint64, with no optional library dependency.
class Integer {
    static constexpr uint64_t base = 1000000000;
    std::vector<uint32_t> digits_;
    int sign_ = 0;
    void trim() { while (!digits_.empty() && digits_.back() == 0) digits_.pop_back(); if (digits_.empty()) sign_ = 0; }
    static int magnitude(const Integer& a, const Integer& b) {
        if (a.digits_.size() != b.digits_.size()) return a.digits_.size() < b.digits_.size() ? -1 : 1;
        for (size_t i = a.digits_.size(); i-- > 0;)
            if (a.digits_[i] != b.digits_[i]) return a.digits_[i] < b.digits_[i] ? -1 : 1;
        return 0;
    }
public:
    Integer() = default;
    explicit Integer(int64_t value) : Integer(std::to_string(value)) {}
    explicit Integer(const std::string& value) {
        size_t first = !value.empty() && (value[0] == '-' || value[0] == '+') ? 1 : 0;
        if (first == value.size()) throw std::invalid_argument("antenna: invalid integer");
        for (size_t i = first; i < value.size(); ++i)
            if (value[i] < '0' || value[i] > '9') throw std::invalid_argument("antenna: invalid integer");
        for (size_t end = value.size(); end > first;) {
            size_t begin = end - first > 9 ? end - 9 : first;
            digits_.push_back(static_cast<uint32_t>(std::stoul(value.substr(begin, end - begin)))); end = begin;
        }
        sign_ = value[0] == '-' ? -1 : 1; trim();
    }
    Integer abs() const { Integer out = *this; if (out.sign_) out.sign_ = 1; return out; }
    friend bool operator>(const Integer& a, const Integer& b) {
        if (a.sign_ != b.sign_) return a.sign_ > b.sign_;
        return a.sign_ * magnitude(a, b) > 0;
    }
    friend Integer operator+(const Integer& a, const Integer& b) {
        if (!a.sign_) return b; if (!b.sign_) return a;
        Integer out;
        if (a.sign_ == b.sign_) {
            out.sign_ = a.sign_; uint64_t carry = 0;
            for (size_t i = 0; i < std::max(a.digits_.size(), b.digits_.size()) || carry; ++i) {
                uint64_t v = carry + (i < a.digits_.size() ? a.digits_[i] : 0) + (i < b.digits_.size() ? b.digits_[i] : 0);
                out.digits_.push_back(v % base); carry = v / base;
            }
        } else {
            const bool larger = magnitude(a, b) >= 0;
            const Integer& big = larger ? a : b; const Integer& small = larger ? b : a;
            out.sign_ = big.sign_; int64_t borrow = 0;
            for (size_t i = 0; i < big.digits_.size(); ++i) {
                int64_t v = int64_t(big.digits_[i]) - (i < small.digits_.size() ? small.digits_[i] : 0) - borrow;
                borrow = v < 0; if (borrow) v += base; out.digits_.push_back(v);
            }
        }
        out.trim(); return out;
    }
    friend Integer operator*(const Integer& a, const Integer& b) {
        Integer out; out.sign_ = a.sign_ * b.sign_;
        out.digits_.assign(a.digits_.size() + b.digits_.size(), 0);
        for (size_t i = 0; i < a.digits_.size(); ++i) {
            uint64_t carry = 0;
            for (size_t j = 0; j < b.digits_.size() || carry; ++j) {
                uint64_t v = out.digits_[i + j] + carry + (j < b.digits_.size() ? uint64_t(a.digits_[i]) * b.digits_[j] : 0);
                out.digits_[i + j] = v % base; carry = v / base;
            }
        }
        out.trim(); return out;
    }
};
struct Rational {
    Integer n, d;
    Rational(Integer num = Integer(), Integer den = Integer(1)) : n(std::move(num)), d(std::move(den)) {}
    explicit Rational(const Fraction& f) : n(f.numerator), d(f.denominator) {
        if (!(d > Integer())) throw std::invalid_argument("antenna: denominator must be positive");
    }
    friend Rational operator+(const Rational& a, const Rational& b) { return {a.n*b.d + b.n*a.d, a.d*b.d}; }
    friend Rational operator*(const Rational& a, const Rational& b) { return {a.n*b.n, a.d*b.d}; }
    friend bool operator>(const Rational& a, const Rational& b) { return a.n*b.d > b.n*a.d; }
    bool abs_greater(int64_t denominator) const { return n.abs()*Integer(denominator) > d; }
    bool abs_at_least(int64_t denominator) const { return !(d > n.abs()*Integer(denominator)); }
};
Rational effective(int64_t area, int64_t perimeter, const Rational& af, const Rational& pf, int64_t dbu) {
    Rational a = af.abs_greater(1000000) ? Rational(Integer(area))*af : Rational();
    Rational p = pf.abs_greater(1000000) ? Rational(Integer(perimeter))*Rational(Integer(dbu))*pf : Rational();
    return a + p;
}
void validate(const Operand& operand, size_t n) {
    if (operand.area.size() != n || operand.perimeter.size() != n)
        throw std::invalid_argument("antenna: totals column lengths differ");
}
std::string spelled(double value) {
    char buffer[64]; std::snprintf(buffer, sizeof(buffer), "%.12g", value); return buffer;
}
ValueColumn numeric(std::string name, const std::vector<double>& values, ColumnView present) {
    ValueColumn out; out.name = std::move(name); out.values = values; out.present = present.widened(); return out;  // the result owns its column
}
std::vector<double> side(std::vector<ValueColumn>& out, const std::string& name, const Operand& operand,
                         int64_t dbu, ColumnView ids) {
    constexpr double epsilon = 1e-10;
    const Rational af(operand.af), pf(operand.pf);
    const bool area_on = af.abs_greater(1000000), perimeter_on = pf.abs_greater(1000000);
    std::vector<double> area(ids.size()), perimeter(ids.size()), eff(ids.size(), 0);
    Column every(ids.size(), 1); const double unit = 1.0 / static_cast<double>(dbu);
    for (size_t i = 0; i < ids.size(); ++i) {
        area[i] = (static_cast<double>(operand.area[ids[i]]) * unit) * unit;
        perimeter[i] = static_cast<double>(operand.perimeter[ids[i]]) * unit;
        if (area_on) eff[i] = area[i] * operand.af.value;
        if (perimeter_on) eff[i] = eff[i] + perimeter[i] * operand.pf.value;
    }
    const Rational delta = af + Rational(Integer(-1));
    const bool normal = !delta.abs_greater(10000000000LL) && !pf.abs_greater(10000000000LL);
    if (normal) out.push_back(numeric("a" + name, eff, every));
    else {
        if (af.abs_greater(10000000000LL)) {
            out.push_back(numeric("a" + name, area, every));
            out.push_back(numeric("a" + name + "_factor", std::vector<double>(ids.size(), operand.af.value), every));
        }
        if (pf.abs_greater(10000000000LL)) {
            out.push_back(numeric("p" + name, perimeter, every));
            out.push_back(numeric("p" + name + "_factor", std::vector<double>(ids.size(), operand.pf.value), every));
        }
        out.push_back(numeric("a" + name + "_eff", eff, every));
    }
    (void)epsilon; return eff;
}
}
Column antenna_verdict(const Fraction& ratio, const Operand& gate, const Operand& metal,
                       const std::vector<Diode>& diodes, int64_t dbu, int threads) {
    if (dbu <= 0 || threads < 0) throw std::invalid_argument("antenna: invalid dbu or thread count");
    const size_t n = gate.area.size(); validate(gate, n); validate(metal, n);
    Rational r(ratio), ga(gate.af), gp(gate.pf), ma(metal.af), mp(metal.pf);
    const Integer dbu_squared = Integer(dbu)*Integer(dbu);
    std::vector<Rational> factors; std::vector<uint8_t> bare;
    for (const auto& diode : diodes) {
        if (diode.area.size() != n) throw std::invalid_argument("antenna: diode column length differs");
        factors.emplace_back(diode.factor); bare.push_back(!factors.back().abs_at_least(10000000000LL));
    }
    Column out(n, 0); const int team = threads > 0 ? threads : omp_get_max_threads();
#pragma omp parallel for num_threads(team) schedule(static)
    for (size_t i = 0; i < n; ++i) {
        auto g = effective(gate.area[i], gate.perimeter[i], ga, gp, dbu);
        if (!(g > Rational(Integer(1)))) continue;
        bool skip = false; Rational limit = r*Rational(dbu_squared);
        for (size_t d = 0; d < diodes.size(); ++d) {
            if (bare[d]) { if (diodes[d].area[i] > 0) { skip = true; break; } }
            else limit = limit + Rational(Integer(diodes[d].area[i]))*factors[d];
        }
        if (skip) continue;
        auto m = effective(metal.area[i], metal.perimeter[i], ma, mp, dbu);
        out[i] = m*Rational(dbu_squared) > g*limit;
    }
    return out;
}
std::vector<ValueColumn> antenna_values(const Fraction& ratio, const Operand& gate,
    const Operand& metal, const std::vector<Diode>& diodes, int64_t dbu,
    ColumnView selected, bool has_selected) {
    if (dbu <= 0) throw std::invalid_argument("antenna: invalid dbu");
    const size_t n = gate.area.size(); validate(gate, n); validate(metal, n);
    for (const auto& diode : diodes) if (diode.area.size() != n) throw std::invalid_argument("antenna: diode column length differs");
    Column ids = selected.widened();  // a working copy, reassigned below when nothing is selected
    if (!has_selected) { ids.resize(n); for (size_t i = 0; i < n; ++i) ids[i] = i; }
    for (auto i : ids) if (i < 0 || static_cast<uint64_t>(i) >= n) throw std::invalid_argument("antenna: selected net out of range");
    std::vector<ValueColumn> out;
    const auto g = side(out, "gate", gate, dbu, ids), m = side(out, "metal", metal, dbu, ids);
    std::vector<double> ratios(ids.size()), limit(ids.size(), ratio.value);
    Column every(ids.size(), 1);
    for (size_t i = 0; i < ids.size(); ++i) ratios[i] = g[i] > 0 ? m[i]/g[i] : std::numeric_limits<double>::quiet_NaN();
    out.insert(out.begin(), numeric("ratio", ratios, every));
    if (!diodes.empty()) {
        ValueColumn areas, factors; areas.name = "adiodes"; factors.name = "diode_factors";
        areas.textual = factors.textual = true; areas.present = factors.present = every;
        std::string factor_text = "(";
        for (size_t d = 0; d < diodes.size(); ++d) { if (d) factor_text += ","; factor_text += spelled(diodes[d].factor.value); }
        factor_text += ")"; factors.text.assign(ids.size(), factor_text);
        const double unit = 1.0/static_cast<double>(dbu);
        for (auto id : ids) {
            std::string text = "(";
            for (size_t d = 0; d < diodes.size(); ++d) {
                if (d) text += ",";
                text += spelled((static_cast<double>(diodes[d].area[id])*unit)*unit);
            }
            areas.text.push_back(text + ")");
        }
        for (const auto& diode : diodes) {
            if (!Rational(diode.factor).abs_at_least(10000000000LL)) continue;
            for (size_t i = 0; i < ids.size(); ++i) {
                double area = (static_cast<double>(diode.area[ids[i]])*unit)*unit;
                limit[i] = limit[i] + area*diode.factor.value;
            }
        }
        out.push_back(std::move(areas)); out.push_back(std::move(factors));
    }
    if (Rational(ratio) > Rational(Integer(1), Integer(10000000000LL))) {
        Column present(ids.size());
        for (size_t i = 0; i < ids.size(); ++i) present[i] = std::abs(limit[i]/ratio.value - 1.0) >= 1e-10;
        out.push_back(numeric("max_ratio_eff", limit, present));
        out.push_back(numeric("max_ratio", std::vector<double>(ids.size(), ratio.value), every));
    }
    return out;
}
}  // namespace davinci::port::p5
