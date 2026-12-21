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

#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace davinci::port::arrays {
// Match the interface's case-sensitive globs by Unicode scalar, independent
// of the process locale. In particular ^ is literal in a bracket expression,
// POSIX character classes have no special meaning and NUL does not end a name.
inline char32_t next_scalar(std::string_view input, size_t& at) {
    const auto first = static_cast<unsigned char>(input[at++]);
    if (first < 0xc0) return first;
    const size_t rest = first >= 0xf0 ? 3 : first >= 0xe0 ? 2 : 1;
    char32_t cp = first & (0x3f >> rest);
    for (size_t k = 0; k < rest; ++k) {
        if (at == input.size() || (static_cast<unsigned char>(input[at]) & 0xc0) != 0x80)
            throw std::invalid_argument("names: invalid UTF-8");
        cp = (cp << 6) | (static_cast<unsigned char>(input[at++]) & 63);
    }
    return cp;
}

inline char32_t next_scalar(std::u32string_view input, size_t& at) {
    return input[at++];
}

inline std::u32string codepoints(std::string_view input) {
    std::u32string result;
    for (size_t at = 0; at < input.size();)
        result.push_back(next_scalar(input, at));
    return result;
}
struct Token {
    enum Kind { literal, any, star, bracket } kind = literal;
    char32_t value = 0;
    bool negated = false;
    std::vector<std::pair<char32_t, char32_t>> ranges;
    bool matches(char32_t c) const {
        if (kind == any) return true;
        if (kind == literal) return c == value;
        bool found = false;
        for (auto [lo, hi] : ranges) found |= lo <= c && c <= hi;
        return found != negated;
    }
};
inline Token bracket_token(const std::u32string& pat, size_t begin, size_t end) {
    Token token; token.kind = Token::bracket;
    std::vector<std::u32string> chunks;
    size_t scan = begin + (pat[begin] == U'!' ? 2 : 1);
    while (true) {
        const auto dash = pat.find(U'-', scan);
        if (dash == std::u32string::npos || dash >= end) break;
        chunks.push_back(pat.substr(begin, dash - begin));
        begin = dash + 1; scan = dash + 3;
    }
    if (begin < end) chunks.push_back(pat.substr(begin, end - begin));
    else chunks.back().push_back(U'-');
    // The interface removes inverted ranges before interpreting negation.
    // That order matters: [a--!] becomes [!] and matches any character.
    for (size_t k = chunks.size() - 1; k > 0; --k) {
        if (chunks[k - 1].back() > chunks[k].front()) {
            chunks[k - 1].pop_back();
            chunks[k - 1] += chunks[k].substr(1);
            chunks.erase(chunks.begin() + k);
        }
    }
    std::vector<std::pair<char32_t, bool>> chars;
    for (size_t k = 0; k < chunks.size(); ++k) {
        if (k) chars.emplace_back(U'-', true);
        for (auto c : chunks[k]) chars.emplace_back(c, false);
    }
    size_t i = 0;
    if (!chars.empty() && chars[0].first == U'!') { token.negated = true; ++i; }
    while (i < chars.size()) {
        if (i + 2 < chars.size() && chars[i + 1].second) {
            token.ranges.emplace_back(chars[i].first, chars[i + 2].first); i += 3;
        } else { token.ranges.emplace_back(chars[i].first, chars[i].first); ++i; }
    }
    return token;
}
class Glob {
    std::vector<Token> tokens_;
public:
    explicit Glob(const std::string& pattern) {
        const auto pat = codepoints(pattern);
        for (size_t i = 0; i < pat.size();) {
            Token token; token.value = pat[i++];
            if (token.value == U'*') {
                token.kind = Token::star;
                if (!tokens_.empty() && tokens_.back().kind == Token::star) continue;
            } else if (token.value == U'?') token.kind = Token::any;
            else if (token.value == U'[') {
                size_t end = i;
                if (end < pat.size() && pat[end] == U'!') ++end;
                if (end < pat.size() && pat[end] == U']') ++end;
                while (end < pat.size() && pat[end] != U']') ++end;
                if (end < pat.size()) {
                    token = bracket_token(pat, i, end);
                    i = end + 1;
                }
            }
            tokens_.push_back(std::move(token));
        }
    }
    template<class Text> bool matches(const Text& name) const {
        // Whole-name wildcard matching, with backtracking only to the most
        // recent star; no recursion or locale-dependent regular expressions.
        size_t at = 0, token = 0, star = tokens_.size(), retry = 0;
        while (at < name.size()) {
            size_t next = at;
            if (token < tokens_.size() && tokens_[token].kind == Token::star) {
                star = token++; retry = at;
            } else if (token < tokens_.size() && tokens_[token].matches(next_scalar(name, next))) {
                ++token; at = next;
            } else if (star != tokens_.size() && retry < name.size()) {
                next_scalar(name, retry);
                token = star + 1; at = retry;
            } else return false;
        }
        while (token < tokens_.size() && tokens_[token].kind == Token::star) ++token;
        return token == tokens_.size();
    }
};

}  // namespace davinci::port::arrays
