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

#include "port/p2/reduction.hpp"
#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <stdexcept>
namespace davinci::port::p2 {
std::vector<double> reduce_numbers(const std::vector<double>& values,
                                  const std::vector<int64_t>& start, const std::vector<int32_t>& rows) {
    const int64_t n=static_cast<int64_t>(start.size())-1;
    std::vector<double> output(static_cast<size_t>(std::max<int64_t>(n,0)),std::numeric_limits<double>::quiet_NaN());
    std::exception_ptr failure;
#pragma omp parallel for schedule(static)
    for (int64_t g=0; g<n; ++g) {
        try {
            for (int64_t k=start[g]; k<start[g+1]; ++k) {
                const double value=values.at(static_cast<size_t>(rows[k]));
                if (!std::isnan(value) && (std::isnan(output[g]) || value>output[g])) output[g]=value;
            }
            if (std::isinf(output[g])) output[g]=std::numeric_limits<double>::quiet_NaN();
        } catch (...) {
#pragma omp critical(p2_number_error)
            { if (!failure) failure=std::current_exception(); }
        }
    }
    if (failure) std::rethrow_exception(failure);
    return output;
}
void reduce_strings(const std::vector<std::string>& values,const std::vector<uint8_t>& present,
                    const std::vector<int64_t>& start, const std::vector<int32_t>& rows,
                    std::vector<std::string>& output,std::vector<uint8_t>& found) {
    const int64_t n=static_cast<int64_t>(start.size())-1;
    output.resize(static_cast<size_t>(std::max<int64_t>(n,0))); found.assign(output.size(),0);
    std::exception_ptr failure;
#pragma omp parallel for schedule(static)
    for (int64_t g=0; g<n; ++g) {
        try {
            for (int64_t k=start[g]; k<start[g+1]; ++k) if (present.at(static_cast<size_t>(rows[k]))) {
                const auto& value=values.at(static_cast<size_t>(rows[k]));
                if (!found[g] || value>output[g]) { output[g]=value; found[g]=1; }
            }
        } catch (...) {
#pragma omp critical(p2_string_error)
            { if (!failure) failure=std::current_exception(); }
        }
    }
    if (failure) std::rethrow_exception(failure);
}
}
