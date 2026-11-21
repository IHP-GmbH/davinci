// SPDX-License-Identifier: GPL-3.0-or-later
// This program is free software under version 3 or later of the GNU General Public License.
// It is distributed without any warranty; see <https://www.gnu.org/licenses/>.
#pragma once
#include <cstdint>
#include <limits>
#include <string>
#include "machine/math.hpp"

namespace davinci::machine::math {
// Check nonnegative element/byte counts before pointer arithmetic or allocation.
inline bool count_fits(std::int64_t n, std::uint64_t width = 8) {
    return n >= 0 && width && static_cast<std::uint64_t>(n) <=
        static_cast<std::uint64_t>(std::numeric_limits<std::ptrdiff_t>::max()) / width;
}
// Multiply nonnegative dimensions into a signed count without overflow.
inline bool product(std::int64_t a, std::int64_t b, std::int64_t& out) {
    if (a < 0 || b < 0 || (b && a > INT64_MAX / b)) return false;
    out = a * b; return true;
}
// Validate all matrix arrays and work before reading inputs; empty output needs no inputs.
inline bool matrix_shape(std::int64_t m, std::int64_t n, std::int64_t k,
                         std::int64_t& ac, std::int64_t& bc, std::int64_t& cc, std::int64_t& work) {
    ac = bc = cc = work = 0;
    if (m < 0 || n < 0 || k < 0) return false;
    if (!m || !n) return true;
    return product(m,k,ac) && product(k,n,bc) && product(m,n,cc) &&
        product(cc,k,work) && count_fits(ac) && count_fits(bc) && count_fits(cc);
}
// Validate grid, output and padded prefix table dimensions before any arithmetic or proof.
inline bool window_shape(const WindowSpec& s, std::int64_t& cells, std::int64_t& outputs) {
    std::int64_t table = 0;
    if (s.rows < 0 || s.cols < 0 || s.rows == INT64_MAX || s.cols == INT64_MAX ||
        s.window_rows <= 0 || s.window_cols <= 0 || s.step_rows <= 0 || s.step_cols <= 0) return false;
    return product(s.rows,s.cols,cells) && count_fits(cells) &&
        product(s.out_rows(),s.out_cols(),outputs) && count_fits(outputs) &&
        product(s.rows+1,s.cols+1,table) && count_fits(table);
}
// Validate CSR row offsets before using them to size or index an edge array.
inline bool sparse_shape(const std::int64_t* starts, std::int64_t rows) {
    if (!count_fits(rows) || rows == INT64_MAX || !count_fits(rows + 1)) return false;
    if (!rows) return true;
    if (!starts || starts[0] != 0) return false;
    for (std::int64_t i=0; i<rows; ++i)
        if (starts[i+1] < starts[i] || !count_fits(starts[i+1],4)) return false;
    return true;
}
// Supply a uniform decline diagnostic without touching output.
inline bool shape_ok(bool valid, std::string& why) {
    if (!valid) why = "negative, unsupported or unrepresentable shape";
    return valid;
}
}  // namespace davinci::machine::math
