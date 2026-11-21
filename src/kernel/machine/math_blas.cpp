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

// THE DENSE-MATRIX LIBRARY BACKEND (machine/library_backend.hpp): a host BLAS opened at run
// time, answering DenseGemm. The router offers the product only where gemm_is_exact proves
// every partial sum an exactly representable integer, so the library's blocking, summation order
// and fused multiply-adds cannot change a bit; the calibration and the tests still compare the
// answers with the CPU backend's bit for bit.
//
// Which libraries: a BLAS whose worker count can be set (the helper sets it to the dispatch's
// thread grant before the first call, and exports the thread variable before the library loads,
// so its start-up pool is no larger either). Recognised by their symbols, in this order:
//   scipy_cblas_dgemm64_ + scipy_openblas_set_num_threads64_   numpy's / scipy's bundled
//                                                              OpenBLAS (64-bit integers)
//   cblas_dgemm64_       + openblas_set_num_threads64_         an OpenBLAS built for 64-bit integers
//   cblas_dgemm          + openblas_set_num_threads            the usual OpenBLAS (32-bit integers)
//   cblas_dgemm          + bli_thread_set_num_threads          BLIS
// A library without any of these declines (its threads could not be bounded). numpy's wheels
// carry the first, so the backend exists wherever the engine runs, with no packaging cost.

#include <dlfcn.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "machine/checked_shape.hpp"
#include "machine/helper_protocol.hpp"
#include "machine/isolated_call.hpp"
#include "machine/library_backend.hpp"
#include "machine/math.hpp"

namespace davinci::machine::math {

namespace {

// The C interface's published enumeration values: row-major 101, no transpose 111.
constexpr int kRowMajor = 101;
constexpr int kNoTranspose = 111;

using Gemm32 = void (*)(int, int, int, std::int32_t, std::int32_t, std::int32_t, double, const double*,
                        std::int32_t, const double*, std::int32_t, double, double*, std::int32_t);
using Gemm64 = void (*)(int, int, int, std::int64_t, std::int64_t, std::int64_t, double, const double*,
                        std::int64_t, const double*, std::int64_t, double, double*, std::int64_t);

// One recognised symbol family of a BLAS.
struct Family {
    const char* gemm;
    const char* set_threads;
    bool wide;          // 64-bit integer arguments
    bool wide_threads;  // the thread setter takes a 64-bit integer
};
constexpr Family kFamilies[] = {
    {"scipy_cblas_dgemm64_", "scipy_openblas_set_num_threads64_", true, false},
    {"cblas_dgemm64_", "openblas_set_num_threads64_", true, false},
    {"cblas_dgemm", "openblas_set_num_threads", false, false},
    {"cblas_dgemm", "bli_thread_set_num_threads", false, true},
};

// The library of this helper process, opened once (a nested call in the calibration helper
// reuses it).
struct Bound {
    std::mutex mutex;
    std::string path, error;
    void* gemm = nullptr;
    void* set_threads = nullptr;
    const Family* family = nullptr;
};
Bound& bound() {
    static Bound instance;
    return instance;
}

// Open `path` with its worker variables set to `threads` and bind its family; throws with the
// reason. O(families).
Bound& open_once(const std::string& path, int threads) {
    Bound& state = bound();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (state.family) {
        if (state.path != path) throw std::runtime_error("another dense-matrix library is already open");
        return state;
    }
    if (!state.path.empty()) throw std::runtime_error(state.error);
    state.path = path;
    // The library sizes its start-up pool from these; this helper process is ours alone.
    const std::string count = std::to_string(threads);
    for (const char* variable : {"OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS", "OMP_NUM_THREADS"}) {
        ::setenv(variable, count.c_str(), 1);
    }
    void* handle = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        const char* text = ::dlerror();
        state.error = text ? text : (path + ": dlopen failed");
        throw std::runtime_error(state.error);
    }
    for (const Family& family : kFamilies) {
        void* gemm = ::dlsym(handle, family.gemm);
        void* setter = ::dlsym(handle, family.set_threads);
        if (gemm && setter) {
            state.gemm = gemm;
            state.set_threads = setter;
            state.family = &family;
            return state;
        }
    }
    state.error = "no dense product with a worker-count control";
    throw std::runtime_error(state.error);
}

// Set the bound library's worker count. O(1).
void set_threads(const Bound& library, int threads) {
    if (library.family->wide_threads) {
        reinterpret_cast<void (*)(std::int64_t)>(library.set_threads)(threads);
    } else {
        reinterpret_cast<void (*)(int)>(library.set_threads)(threads);
    }
}

// THE HELPER TASK. Request: op (int; -1 = open and report), threads (int), library (text), then
// for DenseGemm m, n, k (int64) and a, b. Answer: c's bytes, or the family's product symbol.
std::string blas_task(const std::string& input) {
    detail::TaskReader request(input);
    const auto op = request.scalar<int>();
    const auto threads = std::max(1, request.scalar<int>());
    const auto library_path = request.text();
    if (op == -1) {  // the probe answers its reason instead of failing, so the log can say why
        try {
            open_once(library_path, threads);
        } catch (const std::exception& error) {
            return std::string("!") + error.what();
        }
    }
    Bound& library = open_once(library_path, threads);
    set_threads(library, threads);
    if (op == -1) {
        request.finish();
        return library.family->gemm;
    }
    if (op != static_cast<int>(Op::DenseGemm)) throw std::invalid_argument("operation not offered by the library");
    const auto m = request.scalar<std::int64_t>(), n = request.scalar<std::int64_t>(), k = request.scalar<std::int64_t>();
    const auto a = request.array<double>();
    const auto b = request.array<double>();
    request.finish();
    std::int64_t ac = 0, bc = 0, cc = 0, work = 0;
    if (!matrix_shape(m, n, k, ac, bc, cc, work) || a.size() != static_cast<std::size_t>(ac) ||
        b.size() != static_cast<std::size_t>(bc) || !cc || !k) {
        throw std::invalid_argument("invalid matrix shape");
    }
    if (!gemm_is_exact(a.data(), ac, b.data(), bc, k)) throw std::invalid_argument("the product is not provably exact");
    std::vector<double> c(static_cast<std::size_t>(cc));
    if (library.family->wide) {
        reinterpret_cast<Gemm64>(library.gemm)(kRowMajor, kNoTranspose, kNoTranspose, m, n, k, 1.0, a.data(), k,
                                               b.data(), n, 0.0, c.data(), n);
    } else {
        constexpr std::int64_t narrow = std::numeric_limits<std::int32_t>::max();
        if (m > narrow || n > narrow || k > narrow) throw std::invalid_argument("dimension past the library's integers");
        reinterpret_cast<Gemm32>(library.gemm)(kRowMajor, kNoTranspose, kNoTranspose, static_cast<std::int32_t>(m),
                                               static_cast<std::int32_t>(n), static_cast<std::int32_t>(k), 1.0,
                                               a.data(), static_cast<std::int32_t>(k), b.data(),
                                               static_cast<std::int32_t>(n), 0.0, c.data(),
                                               static_cast<std::int32_t>(n));
    }
    return std::string(reinterpret_cast<const char*>(c.data()), c.size() * sizeof(double));
}

// The caller-side proxy: identity and offers only; the product is a helper request.
class BlasBackend final : public Backend {
    BackendInfo info_;

public:
    // Bind the proxy to one library path; nothing is opened in the caller. O(1).
    explicit BlasBackend(const std::string& library) {
        info_.id = "blas:" + library;
        info_.device_key = "host";
        info_.api = "blas";
        info_.library = library;
    }
    // Borrow the identity. O(1).
    const BackendInfo& info() const override { return info_; }
    // The dense product only. O(1).
    bool offers(Op op) const override { return op == Op::DenseGemm; }

    // c = a b on the library (the router has already proven it exact). O(m k + k n) transport.
    bool dense_gemm(std::int64_t m, std::int64_t n, std::int64_t k, const double* a, const double* b, double* c,
                    std::string& why) override try {
        std::int64_t ac = 0, bc = 0, cc = 0, work = 0;
        if (!shape_ok(matrix_shape(m, n, k, ac, bc, cc, work), why)) return false;
        if (!cc) return true;
        if (!k) { std::fill(c, c + cc, 0.0); return true; }
        const auto limit = static_cast<std::size_t>(std::min<std::int64_t>(DispatchScope::host_remaining(), 512ll << 20) / 4);
        detail::TaskWriter request(limit);
        request.scalar(static_cast<int>(Op::DenseGemm));
        request.scalar(DispatchScope::threads() > 0 ? DispatchScope::threads() : 1);
        request.text(info_.library);
        request.scalar(m);
        request.scalar(n);
        request.scalar(k);
        request.array(a, static_cast<std::size_t>(ac));
        request.array(b, static_cast<std::size_t>(bc));
        std::string answer;
        const auto bytes = static_cast<std::size_t>(cc) * sizeof(double);
        if (!run_library_task(blas_task, request, bytes, answer, why)) return false;
        if (answer.size() != bytes) { why = "library answer has the wrong size"; return false; }
        std::memcpy(c, answer.data(), bytes);
        return true;
    } catch (const std::exception& error) {
        why = error.what();
        return false;
    }
};

}  // namespace

// Probe the candidates in a helper (first that opens with a recognised family wins). O(candidates).
std::unique_ptr<Backend> make_blas_backend(const std::vector<std::string>& libraries, std::string& why) {
    std::string reasons;
    for (const std::string& library : libraries) {
        if (library.empty()) continue;
        detail::TaskWriter request;
        request.scalar(-1);
        request.scalar(1);
        request.text(library);
        std::string answer, failure;
        if (run_library_task(blas_task, request, 64, answer, failure)) {
            if (!answer.empty() && answer[0] != '!') return std::make_unique<BlasBackend>(library);
            failure = answer.size() > 1 ? answer.substr(1) : "unexpected probe answer";
        }
        reasons += (reasons.empty() ? "" : "; ") + library + ": " + failure;
    }
    why = reasons.empty() ? "no dense-matrix library named" : reasons;
    return nullptr;
}

// The dense-matrix proxy from its identity (library_backend.hpp). O(1).
std::unique_ptr<Backend> make_blas_proxy(const std::string& library) { return std::make_unique<BlasBackend>(library); }

}  // namespace davinci::machine::math
