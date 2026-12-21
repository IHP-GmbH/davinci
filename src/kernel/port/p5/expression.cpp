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
#include "port/p5/expression.hpp"
#include "port/p8/payload_columns.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <ranges>
#include <stdexcept>
#include <omp.h>

namespace davinci::port::p5 {
namespace {
using Values = std::map<std::string, Value>;
struct Context {
    size_t rows;
    Values variables, locals, scalars;
    std::map<std::string, Values> keyed;
    ExpressionResult out;
};
Value numeric(size_t rows, double scalar) { Value out; out.numbers.assign(rows, scalar); return out; }
Value textual(size_t rows, const std::string& scalar) { Value out; out.textual = true; out.strings.assign(rows, scalar); return out; }
bool is_text(const Value& v, size_t row) {
    return v.textual || (!v.string_mask.empty() && v.string_mask[row]);
}
bool truth(const Value& v, size_t row) {
    if (is_text(v, row)) return !v.strings[row].empty();
    if (v.object_kind) return true;
    return !std::isnan(v.numbers[row]) && v.numbers[row] != 0;
}
void number(const Value& v, const std::string& op) {
    if (v.textual || v.object_kind) throw std::invalid_argument(op + " needs a number, got a string property");
}
std::string literal(const Expr& e, const std::string& op) {
    if (e.kind != "str" && e.kind != "name") throw std::invalid_argument(op + " needs a property name written out, not a computed one");
    return e.text;
}
Value eval(const Expr& e, Context& ctx);
Value binary(const Expr& e, Context& ctx) {
    auto a = eval(e.children.at(0), ctx), b = eval(e.children.at(1), ctx);
    const auto& op = e.text;
    if (op != "&&" && op != "||" && op != "==" && op != "!=") { number(a, op); number(b, op); }
    auto out = numeric(ctx.rows, 0);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < ctx.rows; ++i) {
        if (op == "&&") out.numbers[i] = truth(a, i) && truth(b, i);
        else if (op == "||") out.numbers[i] = truth(a, i) || truth(b, i);
        else if (op == "==" || op == "!=") {
            const bool ta = is_text(a, i), tb = is_text(b, i);
            bool same = ta == tb && (ta ? a.strings[i] == b.strings[i] : a.numbers[i] == b.numbers[i]);
            out.numbers[i] = op == "==" ? same : !same;
        } else {
            const double x = a.numbers[i], y = b.numbers[i];
            if (op == "+") out.numbers[i] = x + y;
            else if (op == "-") out.numbers[i] = x - y;
            else if (op == "*") out.numbers[i] = x * y;
            else if (op == "/") out.numbers[i] = x / y;
            else if (op == "%") out.numbers[i] = std::fmod(x, y);
            else if (op == "<") out.numbers[i] = x < y;
            else if (op == "<=") out.numbers[i] = x <= y;
            else if (op == ">") out.numbers[i] = x > y;
            else if (op == ">=") out.numbers[i] = x >= y;
        }
    }
    return out;
}
Value call(const Expr& e, Context& ctx) {
    const auto& name = e.text;
    if (name == "put") {
        if (e.children.size() != 2) throw std::invalid_argument("put(name, value) takes a name and a value");
        auto key = literal(e.children[0], name); auto value = eval(e.children[1], ctx);
        ctx.out.written[key] = value; return value;
    }
    if (name == "skip") {
        if (e.children.size() > 1) throw std::invalid_argument("skip takes one argument at most");
        auto flag = e.children.empty() ? numeric(ctx.rows, 1) : eval(e.children[0], ctx);
        auto out = numeric(ctx.rows, 0);
        for (size_t i = 0; i < ctx.rows; ++i) { out.numbers[i] = truth(flag, i); ctx.out.skipped[i] |= static_cast<int64_t>(out.numbers[i]); }
        return out;
    }
    if (name == "value") {
        if (e.children.size() != 1) throw std::invalid_argument("value(name) takes exactly one name");
        literal(e.children[0], name); return numeric(ctx.rows, std::numeric_limits<double>::quiet_NaN());
    }
    auto table = ctx.keyed.find(name);
    if (table != ctx.keyed.end()) {
        if (e.children.size() != 1) throw std::invalid_argument(name + "(symbol) takes exactly one symbol");
        auto key = literal(e.children[0], name); auto value = table->second.find(key);
        if (value == table->second.end()) throw std::invalid_argument(name + "(" + key + "): no secondary layer was given that name");
        return value->second;
    }
    throw std::invalid_argument(name + "() is not part of the expression language this engine implements");
}
Value eval(const Expr& e, Context& ctx) {
    if (e.kind == "num") return numeric(ctx.rows, e.number);
    if (e.kind == "str") return textual(ctx.rows, e.text);
    if (e.kind == "seq") {
        Value out = numeric(ctx.rows, 0);
        for (const auto& child : e.children) out = eval(child, ctx);
        return out;
    }
    if (e.kind == "var") { auto out = eval(e.children.at(0), ctx); ctx.locals[e.text] = out; return out; }
    if (e.kind == "name") {
        for (const auto* table : {&ctx.locals, &ctx.variables, &ctx.scalars}) {
            auto at = table->find(e.text); if (at != table->end()) return at->second;
        }
        if (e.text == "skip") { std::fill(ctx.out.skipped.begin(), ctx.out.skipped.end(), 1); return numeric(ctx.rows, 1); }
        throw std::invalid_argument("'" + e.text + "' is not a variable, a property or anything this expression language provides");
    }
    if (e.kind == "call") return call(e, ctx);
    if (e.kind == "bin") return binary(e, ctx);
    if (e.kind == "un") {
        auto value = eval(e.children.at(0), ctx), out = numeric(ctx.rows, 0);
        if (e.text != "!") number(value, "unary " + e.text);
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < ctx.rows; ++i) out.numbers[i] = e.text == "!" ? !truth(value, i) : e.text == "-" ? -value.numbers[i] : value.numbers[i];
        return out;
    }
    if (e.kind == "if") {
        auto flag = eval(e.children.at(0), ctx), yes = eval(e.children.at(1), ctx), no = eval(e.children.at(2), ctx);
        Value out;
        out.object_kind = yes.textual || no.textual || yes.object_kind || no.object_kind;
        out.numbers.resize(ctx.rows);
        if (out.object_kind) { out.strings.resize(ctx.rows); out.string_mask.resize(ctx.rows); }
        for (size_t i = 0; i < ctx.rows; ++i) {
            const Value& chosen = truth(flag, i) ? yes : no;
            const bool text = is_text(chosen, i);
            if (text) out.strings[i] = chosen.strings[i];
            else out.numbers[i] = chosen.numbers[i];
            if (out.object_kind) out.string_mask[i] = text;
        }
        return out;
    }
    if (e.kind == "attr") throw std::invalid_argument("shape is not a measurement this engine provides per net");
    throw std::invalid_argument("expression: unsupported syntax node");
}
Value measure(ColumnView total, ColumnView net, double factor) {
    Value out; out.numbers.resize(net.size());
    for (auto id : net) if (id < 0 || static_cast<uint64_t>(id) >= total.size()) throw std::invalid_argument("evaluate_nets: net id out of range");
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < net.size(); ++i) out.numbers[i] = factor*static_cast<double>(total[net[i]]);
    return out;
}
}
ExpressionResult evaluate_nets(const Expr& program, ColumnView net, ColumnView area,
    ColumnView boundary, const std::vector<NetMeasure>& secondary, int64_t dbu,
    const std::map<std::string, Value>& variables) {
    if (dbu <= 0) throw std::invalid_argument("evaluate_nets: invalid dbu");
    Context ctx; ctx.rows = net.size(); ctx.out.skipped.assign(ctx.rows, 0);
    for (const auto& [key, value] : variables) {
        Value out; out.textual = value.textual;
        size_t count = value.textual ? value.strings.size() : value.numbers.size();
        if (count == 1) out = value.textual ? textual(ctx.rows, value.strings[0]) : numeric(ctx.rows, value.numbers[0]);
        else if (count == ctx.rows) out = value;
        else throw std::invalid_argument("evaluate_nets: variable column size differs from primary");
        ctx.variables[key] = std::move(out);
    }
    const double unit = 1.0/static_cast<double>(dbu), square = unit*unit;
    ctx.scalars["area"] = measure(area, net, square); ctx.scalars["perimeter"] = measure(boundary, net, unit);
    ctx.keyed["area"] = {}; ctx.keyed["perimeter"] = {};
    for (const auto& m : secondary) {
        ctx.keyed["area"][m.name] = measure(m.area, net, square);
        ctx.keyed["perimeter"][m.name] = measure(m.boundary, net, unit);
    }
    eval(program, ctx); return ctx.out;
}
void property_text(const std::vector<std::string>& values, ColumnView mask, ColumnView ids,
                   std::vector<std::string>& text, std::vector<uint8_t>& present) {
    text.resize(ids.size());
    present.resize(ids.size());
    std::transform(ids.begin(), ids.end(), present.begin(), [&](int64_t row) { return mask[row] != 0; });
    std::transform(ids.begin(), ids.end(), present.begin(), text.begin(), [&](int64_t row, uint8_t valid) {
        return valid ? values[row] : std::string{};
    });
}

void check_property_rows(ColumnView ids, size_t count) {
    if (std::any_of(ids.begin(), ids.end(), [count](int64_t row) {
            return row < 0 || static_cast<uint64_t>(row) >= count;
        }))
        throw std::invalid_argument("property: row index outside value column");
}

void property_numbers(const double* values, ColumnView mask, ColumnView ids, double* out) {
    std::transform(ids.begin(), ids.end(), out, [&](int64_t row) {
        if (!mask[row]) return std::numeric_limits<double>::quiet_NaN();
        double value;
        std::memcpy(&value, reinterpret_cast<const unsigned char*>(values) + row * sizeof(value), sizeof(value));
        return value;
    });
}

// NumPy normalizes all nonzero bool bytes when casting a value to double.
void import_variable(p8::Column input, Value& out) {
    out.numbers.resize(input.size);
    if (input.type != p8::Bool) {
        p8::import_numbers(input, out.numbers);
        return;
    }
    const auto rows = std::views::iota(int64_t{0}, input.size);
    std::ranges::transform(rows, out.numbers.begin(), [&](int64_t row) { return input.integer(row) != 0; });
}

void gather_property_numbers(p8::Column input, ColumnView mask, ColumnView ids, double* out) {
    std::transform(ids.begin(), ids.end(), out, [&](int64_t row) {
        if (!mask[row]) return std::numeric_limits<double>::quiet_NaN();
        return input.type == p8::Bool ? static_cast<double>(input.integer(row) != 0) : input.real(row);
    });
}

bool prepare_written(const Value& value, std::vector<double>& numbers, std::vector<std::string>& text,
                     std::vector<uint8_t>& present) {
    // An object column is admitted as text by the property store, including
    // an empty object column. A numeric element would fail its string encoder.
    if (value.object_kind && std::find(value.string_mask.begin(), value.string_mask.end(), 0)
                             != value.string_mask.end()) return false;
    if (value.textual || value.object_kind) {
        text = value.strings;
        present.assign(text.size(), 1);
    } else {
        numbers = value.numbers;
    }
    return true;
}

Column lookup_keys(ColumnView keys, ColumnView ids) {
    if (!std::is_sorted(keys.begin(), keys.end())) throw std::invalid_argument("properties: keys must be sorted");
    Column out(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        auto at = std::lower_bound(keys.begin(), keys.end(), ids[i]);
        if (at == keys.end() || *at != ids[i]) throw std::invalid_argument("properties: net key absent");
        out[i] = at - keys.begin();
    }
    return out;
}
bool same_rings(ColumnView ax, ColumnView ay, ColumnView as,
                 ColumnView bx, ColumnView by, ColumnView bs) {
    const auto same = [](ColumnView a, ColumnView b) {
        return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin());
    };
    return same(ax, bx) && same(ay, by) && same(as, bs);
}
}  // namespace davinci::port::p5
