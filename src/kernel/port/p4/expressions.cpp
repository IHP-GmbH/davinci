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

#include "port/p4/expressions.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <cctype>
#include <iterator>
#include <limits>
#include <numeric>
#include <ranges>
#include <stdexcept>
#include <utility>

namespace davinci::port::p4 {
void Column::number(double value) { numbers.push_back(value); }
void Column::string(const std::string& value) { text = true; strings.push_back(value); present.push_back(1); }
void Column::missing() { text = true; strings.emplace_back(); present.push_back(0); }
std::size_t Column::size() const { return text ? strings.size() : numbers.size(); }
namespace {
std::size_t at(const Column& c, std::size_t i) { return c.size() == 1 ? 0 : i; }
void require_elements(const Column& column, std::int64_t count) {
    if (column.size() != 1 && static_cast<std::size_t>(count) > column.size())
        throw std::invalid_argument("expression column has the wrong row count");
}
void validate_truth(const Column& c) {
    if (!c.literal_text) return;
    for (const auto& value : c.strings) {
        char* end = nullptr;
        std::strtod(value.c_str(), &end);
        if (end == value.c_str())
            throw std::invalid_argument("could not convert string to float: '" + value + "'");
        while (std::isspace(static_cast<unsigned char>(*end))) ++end;
        if (*end) throw std::invalid_argument("could not convert string to float: '" + value + "'");
    }
}
bool truth(const Column& c, std::size_t i) {
    i = at(c, i);
    if (c.literal_text) {
        const double value = std::strtod(c.strings[i].c_str(), nullptr);
        return !std::isnan(value) && value != 0;
    }
    if (c.text) return c.present[i] == 2 ? true : c.present[i] && !c.strings[i].empty();
    return !std::isnan(c.numbers[i]) && c.numbers[i] != 0;
}
void numeric(const Column& c, const std::string& op) {
    if (c.text) throw std::invalid_argument(op + (c.literal_text ? " needs a number, got a string" : " needs a number, got a string property"));
}
double number(const Column& c, std::size_t i) { return c.numbers[at(c, i)]; }
bool equal(const Column& a, const Column& b, std::size_t i) {
    const auto ai = at(a, i), bi = at(b, i);
    const int ak = a.text ? a.present[ai] : 2, bk = b.text ? b.present[bi] : 2;
    if (ak != bk) return false;
    if (ak == 2) return a.numbers[ai] == b.numbers[bi];
    return !ak || a.strings[ai] == b.strings[bi];
}
Column binary(const Column& a, const Column& b, const std::string& op, std::int64_t rows) {
    const bool comparison = op == "==" || op == "!=";
    const bool logical = op == "&&" || op == "||";
    if (logical) { validate_truth(a); validate_truth(b); }
    if (!comparison && !logical) { numeric(a, op); numeric(b, op); }
    Column out;
    out.scalar = !logical && a.scalar && b.scalar;
    out.boolean = comparison || logical || op == "<" || op == "<=" || op == ">" || op == ">=";
    const auto count = out.scalar ? 1 : rows;
    require_elements(a, count);
    if (logical && b.size() != 1 && b.size() < static_cast<size_t>(count)) {
        const auto tail = std::views::iota(static_cast<int64_t>(b.size()), count);
        if (std::ranges::any_of(tail, [&](auto i) { return truth(a, i) == (op == "&&"); }))
            require_elements(b, count);
    } else {
        require_elements(b, count);
    }
    out.numbers.resize(count);
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < count; ++i) {
        double value = 0;
        if (comparison) value = equal(a, b, i) != (op == "!=");
        else if (op == "&&") value = truth(a, i) && truth(b, i);
        else if (op == "||") value = truth(a, i) || truth(b, i);
        else {
            const double x = number(a, i), y = number(b, i);
            if (op == "+") value = x + y;
            else if (op == "-") value = x - y;
            else if (op == "*") value = x * y;
            else if (op == "/") value = x / y;
            else if (op == "%") value = std::fmod(x, y);
            else if (op == "<") value = x < y;
            else if (op == "<=") value = x <= y;
            else if (op == ">") value = x > y;
            else if (op == ">=") value = x >= y;
        }
        out.numbers[i] = value;
    }
    return out;
}
Column unary(const Column& a, const std::string& op, std::int64_t rows) {
    if (op == "!") validate_truth(a);
    if (op != "!") numeric(a, "unary " + op);
    Column out;
    out.scalar = op != "!" && a.scalar;
    out.boolean = op == "!";
    const auto count = out.scalar ? 1 : rows;
    require_elements(a, count);
    out.numbers.resize(count);
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < count; ++i)
        out.numbers[i] = op == "!" ? !truth(a, i) : op == "-" ? -number(a, i) : number(a, i);
    return out;
}
Column choose(const Column& cond, const Column& yes, const Column& no, std::int64_t rows) {
    validate_truth(cond);
    require_elements(cond, rows);
    Column out;
    out.scalar = false;
    out.text = yes.text || no.text;
    if ((yes.size() != 1 && yes.size() < static_cast<size_t>(rows)) ||
        (no.size() != 1 && no.size() < static_cast<size_t>(rows))) {
        std::ranges::for_each(std::views::iota(int64_t{0}, rows), [&](int64_t i) {
            require_elements(truth(cond, i) ? yes : no, i + 1);
        });
    }
    out.numbers.resize(rows);
    if (out.text) {
        out.strings.resize(rows);
        out.present.resize(rows);
        // Copying an owned string can throw. Keep it outside the worker team.
        for (std::int64_t i = 0; i < rows; ++i) {
            const auto& c = truth(cond, i) ? yes : no;
            const auto k = at(c, i);
            const auto tag = c.text ? c.present[k] : 2;
            out.present[i] = tag;
            if (tag == 1) out.strings[i] = c.strings[k];
            if (tag == 2) out.numbers[i] = c.numbers[k];
        }
        return out;
    }
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < rows; ++i) {
        const auto& c = truth(cond, i) ? yes : no;
        out.numbers[i] = c.numbers[at(c, i)];
    }
    return out;
}
}
Program::Program(std::int64_t rows, bool legacy_tree) : rows_(rows), legacy_tree_(legacy_tree) {
    if (!legacy_tree && rows < 0) throw std::invalid_argument("negative expression row count");
    skipped = std::vector<unsigned char>(rows, 0);
}
int Program::add(const std::string& kind, const std::string& op, const std::string& name,
                 const std::vector<int>& children, const Column& value) {
    if (!legacy_tree_) {
        if (kind == "const" && value.size() != 1 && value.size() != static_cast<size_t>(rows_))
            throw std::invalid_argument("expression column has the wrong row count");
        if (kind == "bin" || kind == "if" || kind == "un" || kind == "put" || kind == "var") {
            const size_t arity = kind == "bin" ? 2 : kind == "if" ? 3 : 1;
            if (children.size() != arity) throw std::invalid_argument("invalid expression operand count");
        } else if (kind != "const" && kind != "input" && kind != "missing" && kind != "name" &&
                   kind != "seq" && kind != "skip") {
            throw std::invalid_argument("unsupported expression node");
        }
    }
    if (nodes_.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
        throw std::overflow_error("too many expression nodes");
    nodes_.push_back({kind, op, name, children, value});
    return static_cast<int>(nodes_.size() - 1);
}
void Program::input(const std::string& name, Column value) {
    if (value.size() != 1 && value.size() != static_cast<std::size_t>(rows_))
        throw std::invalid_argument("expression column has the wrong row count");
    // Older compiled bindings do not supply scalar metadata. A multi-row
    // input is always a column, including the empty-column case.
    if (value.size() != 1) value.scalar = false;
    inputs_[name] = std::move(value);
}
Column Program::run(int root) { return eval(root); }
Column Program::eval(int index) {
    const auto& n = nodes_.at(index);
    auto child = [&](size_t position) {
        if (position >= n.children.size()) throw std::invalid_argument("invalid expression operand count");
        return eval(n.children[position]);
    };
    if (n.kind == "const") return n.value;
    if (n.kind == "missing") {
        Column out;
        out.scalar = false;
        out.numbers.assign(rows_, std::numeric_limits<double>::quiet_NaN());
        return out;
    }
    if (n.kind == "input") return inputs_.at(n.name);
    if (n.kind == "name") {
        auto local = locals.find(n.name);
        if (local != locals.end()) {
            if (!legacy_tree_ && local->second.size() != 1 && local->second.size() != static_cast<size_t>(rows_))
                throw std::invalid_argument("expression column has the wrong row count");
            return local->second;
        }
        auto input = inputs_.find(n.name);
        if (input != inputs_.end()) return input->second;
        if (n.name != "skip") throw std::invalid_argument("'" + n.name + "' is not a variable, a property or anything this expression language provides");
        std::fill(skipped.begin(), skipped.end(), 1);
        Column out; out.number(1); out.boolean = true; return out;
    }
    if (n.kind == "seq") {
        Column out; out.number(0);
        for (int child : n.children) out = eval(child);
        return out;
    }
    if (n.kind == "var") return locals[n.name] = child(0);
    if (n.kind == "put") return written[n.name] = child(0);
    if (n.kind == "skip") {
        Column flag;
        if (n.children.empty()) flag.number(1);
        else flag = child(0);
        validate_truth(flag);
        require_elements(flag, rows_);
#pragma omp parallel for schedule(static)
        for (std::int64_t i = 0; i < rows_; ++i) skipped[i] |= truth(flag, i);
        Column out;
        out.scalar = false;
        out.boolean = true;
        out.numbers.resize(rows_);
#pragma omp parallel for schedule(static)
        for (std::int64_t i = 0; i < rows_; ++i) out.numbers[i] = truth(flag, i);
        return out;
    }
    const auto a = child(0);
    if (n.kind == "un") return unary(a, n.op, rows_);
    const auto b = child(1);
    if (n.kind == "bin") return binary(a, b, n.op, rows_);
    if (n.kind == "if") {
        const auto c = child(2);
        return choose(a, b, c, rows_);
    }
    throw std::invalid_argument("unsupported expression node");
}
std::vector<unsigned char> truth_column(const Column& value, std::int64_t rows) {
    validate_truth(value);
    if (rows < 0 || (value.size() != 1 && value.size() != static_cast<size_t>(rows)))
        throw std::invalid_argument("expression column has the wrong row count");
    std::vector<unsigned char> out(rows);
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < rows; ++i) out[i] = truth(value, i);
    return out;
}
bool kept_rows(const unsigned char* skipped, std::int64_t n, std::vector<std::int64_t>& rows) {
    if (!n) return false;
    const auto first = std::find_if(skipped, skipped + n, [](auto flag) { return flag != 0; });
    if (first == skipped + n) return false;
    const int64_t prefix = first - skipped;
    rows.resize(prefix);
    std::iota(rows.begin(), rows.end(), int64_t{0});
    std::ranges::copy_if(std::views::iota(prefix + 1, n), std::back_inserter(rows),
                         [skipped](int64_t i) { return !skipped[i]; });
    return true;
}
Column select_column(const Column& value, const std::vector<std::int64_t>& rows) {
    Column out;
    out.text = value.text;
    out.scalar = false;
    out.boolean = value.boolean;
    for (auto row : rows) if (row < 0 || static_cast<std::size_t>(row) >= value.size())
        throw std::out_of_range("property selection row is out of range");
    if (out.text) {
        out.strings.resize(rows.size());
        out.present.resize(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto src = rows[i];
            out.strings[i] = value.strings[src];
            out.present[i] = value.present[src];
        }
    }
    if (value.numbers.empty()) return out;
    out.numbers.resize(rows.size());
#pragma omp parallel for schedule(static)
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (!out.text || out.present[i] == 2) out.numbers[i] = value.numbers[rows[i]];
    }
    return out;
}
void gather_bytes(const unsigned char* values, std::int64_t count, std::int64_t width, std::int64_t stride,
    const std::vector<std::int64_t>& rows, unsigned char* out) {
    for (auto row : rows) if (row < 0 || row >= count) throw std::out_of_range("selection row is out of range");
    if (!width) return;
#pragma omp parallel for schedule(static)
    for (std::size_t i = 0; i < rows.size(); ++i)
        std::memcpy(out + i*width, values + rows[i]*stride, width);
}
}
