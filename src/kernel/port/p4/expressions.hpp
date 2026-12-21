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

#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace davinci::port::p4 {
struct Column {
    std::vector<double> numbers;
    std::vector<std::string> strings;
    std::vector<unsigned char> present;
    bool text = false;
    bool scalar = true, literal_text = false, boolean = false;
    void number(double value);
    void string(const std::string& value);
    void utf8(const char* bytes, std::size_t length) {
        text = true;
        strings.emplace_back(bytes, length);
        present.push_back(1);
    }
    void missing();
    std::size_t size() const;
};
struct Node {
    std::string kind, op, name;
    std::vector<int> children;
    Column value;
};
class Program {
public:
    explicit Program(std::int64_t rows = 0, bool legacy_tree = false);
    int add(const std::string& kind, const std::string& op, const std::string& name,
            const std::vector<int>& children, const Column& value);
    void input(const std::string& name, Column value);
    void local(const std::string& name, const Column& value) { locals[name] = value; }
    Column run(int root);
    std::map<std::string, Column> written, locals;
    std::vector<unsigned char> skipped;
private:
    std::int64_t rows_;
    bool legacy_tree_;
    std::vector<Node> nodes_;
    std::map<std::string, Column> inputs_;
    Column eval(int index);
};
inline void value_kind(Column& value, bool scalar, bool literal_text, bool boolean) {
    value.scalar = scalar;
    value.literal_text = literal_text;
    value.boolean = boolean;
}
inline void object_number(Column& value, double number) {
    value.text = true;
    value.strings.emplace_back();
    value.present.push_back(2);
    value.numbers.resize(value.present.size());
    value.numbers.back() = number;
}
inline bool scalar_value(const Column& value) { return value.scalar; }
inline bool boolean_value(const Column& value) { return value.boolean; }
std::vector<unsigned char> truth_column(const Column& value, std::int64_t rows);
bool kept_rows(const unsigned char* skipped, std::int64_t n, std::vector<std::int64_t>& rows);
Column select_column(const Column& value, const std::vector<std::int64_t>& rows);
void gather_bytes(const unsigned char* values, std::int64_t count, std::int64_t width, std::int64_t stride,
    const std::vector<std::int64_t>& rows, unsigned char* out);
inline void gather_bytes(const unsigned char* values, std::int64_t count, std::int64_t width,
    const std::vector<std::int64_t>& rows, unsigned char* out) {
    gather_bytes(values, count, width, width, rows, out);
}
}
