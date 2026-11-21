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

// Shared measured costs and run admission; no driver dependency.
#pragma once
#include <algorithm>
#include <array>
#include <limits>
#include <cmath>
#include <stdexcept>

namespace davinci::checks::lane {
struct CostLine {
    double fixed = 0, per_element = 0, per_marker = 0;
    // Predict elapsed seconds from input and output work; O(1), nonnegative counts.
    double seconds(double count, double markers = 0) const { return fixed + per_element * count + per_marker * markers; }
    // Two-point fit for operations without output markers; O(1).
    static CostLine fit(double small_n, double small_s, double large_n, double large_s) {
        if (!(large_n > small_n && small_n > 0 && small_s > 0 && large_s > 0) ||
            !std::isfinite(large_s) || !std::isfinite(small_s))
            throw std::invalid_argument("invalid calibration points");
        const double slope = std::max(0.0, (large_s - small_s) / (large_n - small_n));
        return {std::max(0.0, small_s - slope * small_n), slope};
    }
    // Nonnegative least squares on three (edges, markers, seconds) observations.
    // Enumerate the eight active sets; scale columns before solving to avoid losing
    // the fixed term beside million-edge inputs. O(1), finite nonnegative inputs.
    static CostLine fit(const std::array<std::array<double, 3>, 3>& points) {
        std::array<double, 3> scale{1, 1, 1}, best{};
        for (const auto& p : points) {
            if (!(p[0] > 0 && p[1] >= 0 && p[2] > 0) ||
                !std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]))
                throw std::invalid_argument("invalid marker calibration points");
            scale[1] = std::max(scale[1], p[0]);
            scale[2] = std::max(scale[2], p[1]);
        }
        double best_error = std::numeric_limits<double>::infinity();
        for (unsigned mask = 0; mask < 8; ++mask) {
            double a[3][4]{};
            for (const auto& p : points) {
                const double x[] = {1, p[0] / scale[1], p[1] / scale[2]};
                for (int i = 0; i < 3; ++i) if (mask & (1u << i)) {
                    for (int j = 0; j < 3; ++j) if (mask & (1u << j)) a[i][j] += x[i] * x[j];
                    a[i][3] += x[i] * p[2];
                }
            }
            for (int i = 0; i < 3; ++i) if (!(mask & (1u << i))) a[i][i] = 1;
            bool valid = true;
            for (int i = 0; i < 3; ++i) {
                int pivot = i;
                for (int j = i + 1; j < 3; ++j) if (std::abs(a[j][i]) > std::abs(a[pivot][i])) pivot = j;
                for (int j = 0; j < 4; ++j) std::swap(a[i][j], a[pivot][j]);
                if (std::abs(a[i][i]) < 1e-12) { valid = false; break; }
                const double divisor = a[i][i];
                for (int j = i; j < 4; ++j) a[i][j] /= divisor;
                for (int k = 0; k < 3; ++k) if (k != i) {
                    const double factor = a[k][i];
                    for (int j = i; j < 4; ++j) a[k][j] -= factor * a[i][j];
                }
            }
            if (!valid) continue;
            std::array<double, 3> fit{};
            for (int i = 0; i < 3; ++i) { fit[i] = a[i][3] / scale[i]; valid &= fit[i] >= 0; }
            if (!valid) continue;
            double error = 0;
            for (const auto& p : points) {
                const double residual = fit[0] + fit[1] * p[0] + fit[2] * p[1] - p[2];
                error += residual * residual;
            }
            if (error < best_error) { best_error = error; best = fit; }
        }
        return {best[0], best[1], best[2]};
    }

};
struct OperationCost {
    CostLine cpu, device;
    double startup = 0, few_marker_ratio = 0;
    // Compare CPU and device predictions on the same estimated output work; O(1).
    double saving(double count, double markers = 0) const { return cpu.seconds(count, markers) - device.seconds(count, markers); }
};
// Output density is learned per operation/layer pair, including CPU calls. O(1).
struct MarkerHistory {
    double edges = 0, markers = 0;
    // No history uses the few-marker calibration density, never a fixed threshold.
    double estimate(double count, double initial) const { return count * (edges > 0 ? markers / edges : initial); }
    // Accumulate weighted density so tiny calls do not dominate large observations.
    void record(double count, double rows) { edges += count; markers += rows; }
};
// A run owns one ledger per physical device. Calls with no saving remain on CPU.
// The graph feeds its whole call list before admission; eager feeds each call once.
struct RunPayback {
    double accumulated = 0;
    bool opened = false;
    static bool pays(double saving, double startup) {
        return std::isfinite(saving) && std::isfinite(startup) && startup >= 0 && saving > startup;
    }
    bool consider(double saving, double startup) {
        if (!(saving > 0) || !std::isfinite(saving)) return false;
        accumulated += saving;
        return opened || pays(accumulated, startup);
    }
};
}  // namespace davinci::checks::lane
