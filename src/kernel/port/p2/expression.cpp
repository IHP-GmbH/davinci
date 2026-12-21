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

#include "port/p2/expression.hpp"
#include "port/expression_columns.hpp"
#include "port/p2/reduction.hpp"
#include <cstring>
#include <ranges>
#include <span>
#include "port/ring_measures.hpp"
#include "machine/column_ops.hpp"
#include "bridge/edge_lines.hpp"
#include "geometry/topology.hpp"
#include <cmath>
#include <exception>
#include <limits>
#include <stdexcept>
#include <variant>
#include <algorithm>
#include <cstdlib>
#include <cctype>
#include <atomic>
#include <map>
#include <numeric>
#include <tuple>
#include <utility>
namespace davinci::port::p2 {
namespace {
using Value = std::variant<double, std::string, std::monostate>;
enum class Kind { Number, Object, String, TextArray };
double scalar_number(const std::string& text) {
    char* end=nullptr;
    const double value=std::strtod(text.c_str(),&end);
    if (end==text.c_str()) throw std::invalid_argument("could not convert string to float");
    while (*end && std::isspace(static_cast<unsigned char>(*end))) ++end;
    if (*end) throw std::invalid_argument("could not convert string to float");
    return value;
}
bool truth(const Value& v,Kind kind) {
    if (kind==Kind::Object) {
        if (auto p=std::get_if<std::string>(&v)) return !p->empty();
        return !std::holds_alternative<std::monostate>(v);
    }
    const double x=(kind==Kind::String || kind==Kind::TextArray) ? scalar_number(std::get<std::string>(v)) : std::get<double>(v);
    return !std::isnan(x) && x!=0;
}
std::vector<Kind> types(const std::vector<ExpressionNode>& program,
                         const std::vector<ExpressionColumn>& columns) {
    std::vector<Kind> out;
    for (const auto& node : program) {
        auto child=[&](size_t i) { return out.at(node.inputs.at(i)); };
        Kind kind=Kind::Number;
        if (node.op=="str") kind=Kind::String;
        else if (node.op=="column" && columns.at(node.column).text_kind)
            kind=columns.at(node.column).text_numeric ? Kind::TextArray : Kind::Object;
        else if (node.op=="if" && ((child(1)==Kind::Object || child(1)==Kind::String) ||
                                        (child(2)==Kind::Object || child(2)==Kind::String))) kind=Kind::Object;
        else if ((node.op=="seq" || node.op=="alias") && !node.inputs.empty()) kind=child(node.inputs.size()-1);
        if ((node.op=="bin" && node.text!="&&" && node.text!="||" && node.text!="==" && node.text!="!=") ||
            (node.op=="un" && node.text!="!")) {
            for (size_t i=0;i<node.inputs.size();++i)
                if (child(i)==Kind::Object || child(i)==Kind::String)
                    throw std::invalid_argument("expression arithmetic requires numbers");
        }
        out.push_back(kind);
    }
    // Scalar string truth is checked even for empty geometry, as in a
    // whole-column evaluation. Object property columns use presence truth.
    auto check_truth=[&](size_t i) {
        if (out.at(i)!=Kind::String && out.at(i)!=Kind::TextArray) return;
        while (program.at(i).op!="str" && program.at(i).op!="column") i=program.at(i).inputs.back();
        if (program.at(i).op=="str") scalar_number(program.at(i).text);
        else for (const auto& text : columns.at(program.at(i).column).strings) scalar_number(text);
    };
    for (const auto& node : program) {
        if (node.op=="if" || node.op=="skip" || (node.op=="un" && node.text=="!")) {
            if (!node.inputs.empty()) check_truth(node.inputs.front());
        } else if (node.op=="bin" && node.text!="==" && node.text!="!=")
            for (auto i : node.inputs) if (out.at(i)==Kind::TextArray || node.text=="&&" || node.text=="||") check_truth(i);
        if ((node.op=="un" && node.text!="!") || node.op=="if")
            for (auto i : node.inputs) if (out.at(i)==Kind::TextArray) check_truth(i);
    }
    if (!out.empty()) check_truth(out.size()-1);
    return out;
}
double number(const Value& v,Kind kind) {
    if (kind==Kind::TextArray) return scalar_number(std::get<std::string>(v));
    if (auto p = std::get_if<double>(&v)) return *p;
    if (std::holds_alternative<std::monostate>(v)) return std::numeric_limits<double>::quiet_NaN();
    throw std::invalid_argument("expression arithmetic requires numbers");
}
Value binary(const std::string& op, const Value& a, const Value& b,Kind ak,Kind bk) {
    if (op == "&&") return double(truth(a,ak) && truth(b,bk));
    if (op == "||") return double(truth(a,ak) || truth(b,bk));
    if (op == "==" || op == "!=") {
        const bool equal = a == b;
        return double(op == "==" ? equal : !equal);
    }
    const double x = number(a,ak), y = number(b,bk);
    if (op == "+") return x + y;
    if (op == "-") return x - y;
    if (op == "*") return x * y;
    if (op == "/") return x / y;
    if (op == "%") return std::fmod(x, y);
    if (op == "<") return double(x < y);
    if (op == "<=") return double(x <= y);
    if (op == ">") return double(x > y);
    if (op == ">=") return double(x >= y);
    throw std::invalid_argument("unknown expression operator");
}
struct Measurements { double area=0, width=0, height=0; };
std::atomic<int64_t> perimeter_edges{0};    // edges handed to the whole-layer perimeter pass
using expression_columns::each_row;
using NodeColumn = expression_columns::NodeColumn<Value>;
// One row's area and box (arithmetic over its own vertices; the perimeter and
// the hole count are port/ring_measures', over all rows at once).
Measurements measure(const geometry::LayerPolygons& data, std::span<const int64_t> paths, int64_t dbu) {
    Measurements out;
    if (paths.empty()) return out;
    int64_t x0=0, x1=0, y0=0, y1=0;
    bool first = true;
    __int128 area = 0;
    for (int64_t index : paths) {
        const auto& path = data.paths[index];
        __int128 twice = 0;
        for (size_t i=0; i<path.size(); ++i) {
            const auto& p = path[i];
            const auto& q = path[(i+1)%path.size()];
            twice += static_cast<__int128>(p.x)*q.y - static_cast<__int128>(q.x)*p.y;
            if (index == paths.front()) {
                if (first) { x0=x1=p.x; y0=y1=p.y; first=false; }
                x0=std::min(x0,p.x); x1=std::max(x1,p.x);
                y0=std::min(y0,p.y); y1=std::max(y1,p.y);
            }
        }
        twice = twice < 0 ? -twice : twice;
        area += index == paths.front() ? twice : -twice;
    }
    out.area = static_cast<double>(area) / (2.0 * static_cast<double>(dbu) * static_cast<double>(dbu));
    out.width = static_cast<double>(x1-x0)/dbu;
    out.height = static_cast<double>(y1-y0)/dbu;
    return out;
}
Value measurement(const std::string& key, const Measurements& m) {
    if (key == "shape.area") return m.area;
    if (key == "shape.bbox.width") return m.width;
    if (key == "shape.bbox.height") return m.height;
    throw std::invalid_argument("unknown shape measurement");
}
// The whole program over all rows, NODE BY NODE, as the release before
// evaluated it (python/davinci/expressions.py at 7e98fa4d, _eval 731-959: each
// node once over whole columns): one element-wise pass per node
// (port/expression_columns.hpp), constants kept scalar. Answers per row: kept
// (not skipped and the last node true).
std::vector<uint8_t> evaluate_columns(size_t n, const std::vector<ExpressionNode>& program,
                                      const std::vector<ExpressionColumn>& columns,
                                      const std::vector<Kind>& kinds,
                                      const std::map<std::string, std::vector<double>>& shape) {
    if (n == 0) return {};       // no row is evaluated (the types were checked already)
    std::vector<NodeColumn> values(program.size());
    std::vector<uint8_t> skipped(n, 0);
    for (size_t k = 0; k < program.size(); ++k) {
        const auto& node = program[k];
        auto& out = values[k];
        auto child = [&](size_t i) -> const NodeColumn& { return values.at(node.inputs.at(i)); };
        auto kind = [&](size_t i) { return kinds.at(node.inputs.at(i)); };
        bool scalar = true;
        for (auto i : node.inputs) scalar = scalar && values.at(i).scalar;
        auto pass = [&](auto row_value) { expression_columns::node_pass(out, n, scalar, row_value); };
        if (node.op == "num") pass([&](size_t) { return Value(node.number); });
        else if (node.op == "str") pass([&](size_t) { return Value(node.text); });
        else if (node.op == "missing") pass([&](size_t) { return Value(std::numeric_limits<double>::quiet_NaN()); });
        else if (node.op == "column") {
            const auto& column = columns.at(node.column);
            scalar = false;
            pass([&](size_t r) -> Value {
                if (!column.text_kind) return column.numbers.at(r);
                if (column.present.at(r) == 2) return column.numbers.at(r);
                return column.present.at(r) ? Value(column.strings.at(r)) : Value(std::monostate{});
            });
        } else if (node.op == "shape") {
            const auto& measured = shape.at(node.text);
            scalar = false;
            pass([&](size_t r) -> Value { return measured[r]; });
        } else if (node.op == "bin")
            pass([&](size_t r) { return binary(node.text, child(0).at(r), child(1).at(r), kind(0), kind(1)); });
        else if (node.op == "un")
            pass([&](size_t r) -> Value {
                if (node.text == "!") return double(!truth(child(0).at(r), kind(0)));
                const double x = number(child(0).at(r), kind(0));
                return node.text == "-" ? -x : x;
            });
        else if (node.op == "if")
            pass([&](size_t r) -> Value {
                const size_t chosen = truth(child(0).at(r), kind(0)) ? 1 : 2;
                return kinds.at(k) == Kind::Number ? Value(number(child(chosen).at(r), kind(chosen)))
                                                   : child(chosen).at(r);
            });
        else if (node.op == "skip") {
            pass([&](size_t r) -> Value { return double(node.inputs.empty() || truth(child(0).at(r), kind(0))); });
            each_row(n, [&](size_t r) { skipped[r] |= std::get<double>(out.at(r)) != 0; });
        } else if (node.op == "seq" || node.op == "alias") {
            if (node.inputs.empty()) pass([&](size_t) { return Value(0.); });
            else pass([&](size_t r) { return child(node.inputs.size() - 1).at(r); });
        } else throw std::invalid_argument("unknown expression node");
    }
    std::vector<uint8_t> keep(n, 0);
    if (program.empty()) return keep;
    const auto& last = values.back();
    each_row(n, [&](size_t r) { keep[r] = !skipped[r] && truth(last.at(r), kinds.back()); });
    return keep;
}
}
std::pair<int64_t, int64_t> expression_work() {
    return {expression_columns::node_passes.load(), perimeter_edges.load()};
}

void variable_numbers(ExpressionColumn& out, p8::Column values, size_t count, bool scalar) {
    if (scalar) {
        double value;
        export_property_numbers(values, &value);
        out.numbers.resize(count);
        std::fill(out.numbers.begin(), out.numbers.end(), value);
    } else {
        out.numbers.resize(count);
        export_property_numbers(values, out.numbers.data());
    }
}

// NumPy U columns contain fixed-width UTF-32, padded with trailing zeros.
// Return the first invalid word so the exporter can report its codec error.
size_t variable_unicode(ExpressionColumn& out, const char* data, ptrdiff_t stride,
                        size_t characters, size_t count, bool swapped) {
    out.text_kind = out.text_numeric = true;
    out.numbers.resize(count);
    out.strings.resize(count);
    out.present.assign(count, 1);
    const auto rows = std::views::iota(size_t{0}, count);
    auto invalid = std::ranges::find_if(rows, [&](size_t row) {
        const char* word = data + static_cast<ptrdiff_t>(row) * stride;
        auto codepoint = [&](size_t i) {
            uint32_t ch;
            std::memcpy(&ch, word + i * sizeof(ch), sizeof(ch));
            return swapped ? __builtin_bswap32(ch) : ch;
        };
        size_t length = characters;
        while (length && !codepoint(length - 1)) --length;
        auto& text = out.strings[row];
        for (size_t i = 0; i < length; ++i) {
            const uint32_t ch = codepoint(i);
            if (ch > 0x10ffff || (ch >= 0xd800 && ch <= 0xdfff)) return true;
            if (ch < 0x80) text.push_back(static_cast<char>(ch));
            else {
                const int tails = ch < 0x800 ? 1 : ch < 0x10000 ? 2 : 3;
                const int lead = tails == 1 ? 0xc0 : tails == 2 ? 0xe0 : 0xf0;
                text.push_back(static_cast<char>(lead | (ch >> (6 * tails))));
                for (int shift = 6 * (tails - 1); shift >= 0; shift -= 6)
                    text.push_back(static_cast<char>(0x80 | ((ch >> shift) & 0x3f)));
            }
        }
        return false;
    });
    return invalid == rows.end() ? count : *invalid;
}

ExpressionProgram::Binding& ExpressionProgram::binding(size_t symbol) {
    if (symbols_.size() <= symbol) symbols_.resize(symbol + 1);
    return symbols_[symbol];
}

void ExpressionProgram::argument(size_t symbol, ExpressionColumn* value) {
    auto& slot = binding(symbol);
    slot.column = value ? static_cast<int64_t>(columns.size()) : -1;
    if (value) columns.push_back(std::move(*value));
}

int64_t ExpressionProgram::reference(int64_t symbol) {
    if (symbol < 0 || static_cast<size_t>(symbol) >= symbols_.size()) return -1;
    const auto& bound = symbols_[symbol];
    if (bound.local >= 0) return bound.local;
    if (bound.column < 0) return -1;
    ExpressionNode node;
    node.op = "column";
    node.column = bound.column;
    return lower(node);
}

int64_t ExpressionProgram::lower(ExpressionNode& node) {
    if (node.op == "var") return binding(node.column).local = node.inputs.at(0);
    if (node.op == "call") {
        if (node.text == "put") return node.inputs.at(0);
        node.op = node.text == "skip" ? "skip" : (node.column < 0 ? "missing" : "column");
    } else if (node.op == "attr") {
        if (node.text != "shape.area" && node.text != "shape.perimeter" && node.text != "shape.holes" &&
            node.text != "shape.bbox.width" && node.text != "shape.bbox.height")
            throw std::invalid_argument("unknown shape measurement");
        node.op = "shape";
    }
    nodes_.push_back(std::move(node));
    return static_cast<int64_t>(nodes_.size() - 1);
}

void ExpressionProgram::property(const p8::NumericProps& store, size_t slot) {
    auto& column = columns.at(slot);
    column.text_kind = store.textual(slot);
    column.numbers = store.numbers.at(slot);
    column.strings = store.text.at(slot);
    column.present = store.present.at(slot);
}

void ExpressionProgram::properties(const p8::NumericProps& store) {
    columns.resize(store.numbers.size());
    for (size_t i = 0; i < columns.size(); ++i) property(store, i);
}

std::vector<int64_t> ExpressionProgram::run(api::PolygonSet& source, int64_t dbu, bool rejected) const {
    return expression_rows(source, nodes_, columns, dbu, rejected);
}

std::pair<std::vector<int64_t>, std::vector<int64_t>> ExpressionProgram::partition(api::PolygonSet& source,
                                                                                    int64_t dbu) const {
    return expression_partition(source, nodes_, columns, dbu);
}

void image_columns(std::vector<ExpressionColumn>& columns, size_t first,
                   p5::ColumnView original) {
    if (first > columns.size()) throw std::invalid_argument("invalid expression column range");
    auto variables = std::span(columns).subspan(first);
    if (variables.empty()) return;
    const size_t limit = std::ranges::min_element(variables, {}, [](const auto& col) {
        return col.numbers.size();
    })->numbers.size();
    const auto invalid = [limit](int64_t row) { return row < 0 || static_cast<size_t>(row) >= limit; };
    if (std::any_of(original.begin(), original.end(), invalid))
        throw std::out_of_range("expression image source row outside variable column");

    // Release each stored column as its images become available.
    for (auto& source : variables) {
        ExpressionColumn out;
        out.text_kind = source.text_kind;
        out.text_numeric = source.text_numeric;
        out.numbers.resize(original.size());
        if (!source.strings.empty()) out.strings.resize(original.size());
        if (!source.present.empty()) out.present.resize(original.size());
        each_row(original.size(), [&](size_t i) {
            const auto row = original[i];
            if (invalid(row)) throw std::out_of_range("expression image source row outside variable column");
            out.numbers[i] = source.numbers[row];
            if (!out.strings.empty()) out.strings[i] = source.strings[row];
            if (!out.present.empty()) out.present[i] = source.present[row];
        });
        source = std::move(out);
    }
}

namespace {
// The program's truth for every stored row, from one evaluation over all rows.
std::vector<uint8_t> expression_kept(api::PolygonSet& source,
                                     const std::vector<ExpressionNode>& program,
                                     const std::vector<ExpressionColumn>& columns,
                                     int64_t dbu) {
    if (dbu <= 0) throw std::invalid_argument("dbu must be positive");
    const auto kinds=types(program,columns);
    const auto& data = source.get_data();
    // The rows (a hull and the paths it owns), as every row predicate takes them.
    const auto stored = stored_rows(data);
    const size_t n = static_cast<size_t>(stored.rows);
    // the shape columns the program reads, each once over all rows
    std::map<std::string, std::vector<double>> shape;
    bool need_box = false;
    for (const auto& node : program)
        if (node.op == "shape") {
            if (node.text != "shape.perimeter" && node.text != "shape.holes") need_box = true;
            shape[node.text];
        }
    if (need_box) {
        std::vector<Measurements> measured(n);
        // The native row stream already places each hull before its holes.
        const std::span<const int64_t> paths(stored.ring_path);
        std::vector<size_t> starts(n + 1);
        starts.back() = paths.size();
        std::ranges::for_each(std::views::iota(size_t{0}, paths.size()), [&](size_t i) {
            if (i == 0 || stored.ring_row[i] != stored.ring_row[i - 1])
                starts[stored.ring_row[i]] = i;
        });
        each_row(n, [&](size_t r) {
            measured[r] = measure(data, paths.subspan(starts[r], starts[r + 1] - starts[r]), dbu);
        });
        for (auto& [key, column] : shape) {
            if (key == "shape.perimeter" || key == "shape.holes") continue;
            column.resize(n);
            for (size_t r = 0; r < n; ++r) column[r] = std::get<double>(measurement(key, measured[r]));
        }
    }
    // perimeter and holes: port/ring_measures, the one counter of both predicates
    machine::math::ColumnOps ops;
    auto to_column = [&](const std::vector<int64_t>& values, double scale) {
        std::vector<double> out(values.size());
        each_row(values.size(), [&](size_t r) { out[r] = static_cast<double>(values[r]) / scale; });
        return out;
    };
    if (shape.count("shape.perimeter")) {
        perimeter_edges.fetch_add(stored.off.back(), std::memory_order_relaxed);
        shape["shape.perimeter"] = to_column(stored_perimeters(ops, stored), static_cast<double>(dbu));
    }
    if (shape.count("shape.holes")) shape["shape.holes"] = to_column(stored_hole_counts(ops, stored), 1.0);
    return evaluate_columns(n, program, columns, kinds, shape);
}
}

std::vector<int64_t> expression_rows(api::PolygonSet& source,
                                    const std::vector<ExpressionNode>& program,
                                    const std::vector<ExpressionColumn>& columns,
                                    int64_t dbu, bool rejected) {
    const auto kept = expression_kept(source, program, columns, dbu);
    std::vector<int64_t> rows;
    for (size_t row = 0; row < kept.size(); ++row)
        if (bool(kept[row]) != rejected) rows.push_back(int64_t(row));
    return rows;
}

std::pair<std::vector<int64_t>, std::vector<int64_t>> expression_partition(
    api::PolygonSet& source, const std::vector<ExpressionNode>& program,
    const std::vector<ExpressionColumn>& columns, int64_t dbu) {
    const auto kept = expression_kept(source, program, columns, dbu);
    const auto selected = static_cast<size_t>(std::count_if(kept.begin(), kept.end(), [](uint8_t k) { return k != 0; }));
    std::pair<std::vector<int64_t>, std::vector<int64_t>> out;
    out.first.reserve(selected);
    out.second.reserve(kept.size() - selected);
    for (size_t row = 0; row < kept.size(); ++row)
        (kept[row] ? out.first : out.second).push_back(int64_t(row));
    return out;
}
}
