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

// THE SPARSE-GRAPH LIBRARY BACKEND (machine/library_backend.hpp): SuiteSparse:GraphBLAS, opened
// at run time, answering the two math operations that are sparse linear algebra:
//
//   SegmentedSum         y = N x over the (+, x) semiring on uint64, N the CSR incidence with a
//                        repeated column counted as often as it appears (built with a + dup),
//                        so every row sum wraps modulo 2^64 exactly as the CPU form does.
//   ConnectedComponents  minimum-label hooking with shortcutting: per round the smallest
//                        grandparent among each vertex's neighbours is ONE sparse
//                        matrix-vector product over the (min, second) semiring; the hooks and
//                        the shortcut are elementwise minimum passes. Labels only decrease and
//                        are always vertices of the same component, so the fixed point names
//                        every component by its smallest vertex. The answer is CHECKED before
//                        it is returned (every edge joins equal labels, every label is a root
//                        not above its vertex); a failed check declines.
//
// Every call runs in an ordinary isolated helper; the library's worker count is set to the
// dispatch's thread grant there, and its storage is bounded by the helper's ceiling.

#include <dlfcn.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "machine/checked_shape.hpp"
#include "machine/helper_protocol.hpp"
#include "machine/isolated_call.hpp"
#include "machine/library_backend.hpp"
#include "machine/math.hpp"

namespace davinci::machine::math {
namespace {

// ------------------------------------------------------------------ the library's C interface
// The entry points this backend calls, with the C signatures of the GraphBLAS C API (v2.0, as
// SuiteSparse:GraphBLAS 7 and later export them). Handles are opaque pointers; status 0 is success.
namespace gb {
using Info = int;
using Index = std::uint64_t;
using Handle = void*;
constexpr Info kSuccess = 0;
constexpr int kNonBlocking = 0;
constexpr int kThreadsField = 5;  // the library's global worker-count option

struct Api {
    Info (*init)(int mode) = nullptr;
    Info (*set_threads)(int field, std::int32_t value) = nullptr;
    Info (*matrix_new)(Handle* matrix, Handle type, Index rows, Index cols) = nullptr;
    Info (*matrix_build_u64)(Handle matrix, const Index* rows, const Index* cols, const std::uint64_t* values,
                             Index count, Handle dup) = nullptr;
    Info (*matrix_build_u32)(Handle matrix, const Index* rows, const Index* cols, const std::uint32_t* values,
                             Index count, Handle dup) = nullptr;
    Info (*matrix_free)(Handle* matrix) = nullptr;
    Info (*vector_new)(Handle* vector, Handle type, Index size) = nullptr;
    Info (*vector_build_u64)(Handle vector, const Index* indices, const std::uint64_t* values, Index count,
                             Handle dup) = nullptr;
    Info (*vector_build_u32)(Handle vector, const Index* indices, const std::uint32_t* values, Index count,
                             Handle dup) = nullptr;
    Info (*vector_free)(Handle* vector) = nullptr;
    Info (*vector_entries)(Index* count, Handle vector) = nullptr;
    Info (*vector_tuples_u64)(Index* indices, std::uint64_t* values, Index* count, Handle vector) = nullptr;
    Info (*vector_tuples_u32)(Index* indices, std::uint32_t* values, Index* count, Handle vector) = nullptr;
    Info (*mxv)(Handle out, Handle mask, Handle accumulate, Handle semiring, Handle matrix, Handle in,
                Handle descriptor) = nullptr;
    // Predefined objects (the library exports each as a global handle variable).
    Handle uint64_type = nullptr, uint32_type = nullptr;
    Handle plus_u64 = nullptr, first_u32 = nullptr;
    Handle plus_times_u64 = nullptr, min_second_u32 = nullptr;
};

// Bind every entry point and predefined object of `handle`; false with `why` naming the first
// one missing. O(symbols).
bool bind(void* handle, Api& api, std::string& why) {
    const auto function = [&](const char* name, auto& slot) {
        void* address = ::dlsym(handle, name);
        if (!address) { why = std::string("missing ") + name; return false; }
        slot = reinterpret_cast<std::remove_reference_t<decltype(slot)>>(address);
        return true;
    };
    const auto object = [&](const char* name, Handle& slot) {
        void* address = ::dlsym(handle, name);
        if (!address) { why = std::string("missing ") + name; return false; }
        slot = *static_cast<Handle*>(address);
        return slot != nullptr || (why = std::string("null ") + name, false);
    };
    if (!function("GrB_init", api.init)) return false;
    // The typed option setter exists from 7.x on; the older variadic one takes the same arguments.
    if (!function("GxB_Global_Option_set_INT32", api.set_threads) &&
        !function("GxB_Global_Option_set", api.set_threads)) return false;
    return function("GrB_Matrix_new", api.matrix_new) && function("GrB_Matrix_build_UINT64", api.matrix_build_u64) &&
           function("GrB_Matrix_build_UINT32", api.matrix_build_u32) && function("GrB_Matrix_free", api.matrix_free) &&
           function("GrB_Vector_new", api.vector_new) && function("GrB_Vector_build_UINT64", api.vector_build_u64) &&
           function("GrB_Vector_build_UINT32", api.vector_build_u32) && function("GrB_Vector_free", api.vector_free) &&
           function("GrB_Vector_nvals", api.vector_entries) &&
           function("GrB_Vector_extractTuples_UINT64", api.vector_tuples_u64) &&
           function("GrB_Vector_extractTuples_UINT32", api.vector_tuples_u32) && function("GrB_mxv", api.mxv) &&
           object("GrB_UINT64", api.uint64_type) && object("GrB_UINT32", api.uint32_type) &&
           object("GrB_PLUS_UINT64", api.plus_u64) && object("GrB_FIRST_UINT32", api.first_u32) &&
           object("GrB_PLUS_TIMES_SEMIRING_UINT64", api.plus_times_u64) &&
           object("GrB_MIN_SECOND_SEMIRING_UINT32", api.min_second_u32);
}

// The library of this helper process, opened and initialised once (a nested call inside the
// calibration helper reuses it; the library may be initialised only once per process).
struct Loaded {
    std::mutex mutex;
    std::string path;    // the library opened ("" before the first open)
    std::string error;   // why the first open failed
    Api api;
    bool ready = false;
};
Loaded& loaded() {
    static Loaded instance;
    return instance;
}

// Open, bind and initialise `path` in this process, or confirm the one already open is `path`.
// Throws with the reason when it cannot. O(symbols) the first time.
Api& open(const std::string& path) {
    Loaded& state = loaded();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (state.ready) {
        if (state.path != path) throw std::runtime_error("another sparse-graph library is already open");
        return state.api;
    }
    if (!state.path.empty()) throw std::runtime_error(state.error);
    state.path = path;
    void* handle = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        const char* text = ::dlerror();
        state.error = text ? text : (path + ": dlopen failed");
        throw std::runtime_error(state.error);
    }
    std::string why;
    if (!bind(handle, state.api, why)) { state.error = why; throw std::runtime_error(why); }
    if (state.api.init(kNonBlocking) != kSuccess) {
        state.error = "library initialisation failed";
        throw std::runtime_error(state.error);
    }
    state.ready = true;
    return state.api;
}

// Throw on a library failure status, naming the step. O(1).
void check(Info status, const char* step) {
    if (status != kSuccess) throw std::runtime_error(std::string(step) + " failed with status " + std::to_string(status));
}

// One library matrix or vector, freed on every exit. O(1).
struct Owned {
    const Api& api;
    Handle handle = nullptr;
    bool matrix;
    Owned(const Api& library, bool is_matrix) : api(library), matrix(is_matrix) {}
    ~Owned() { if (handle) (matrix ? api.matrix_free : api.vector_free)(&handle); }
    Owned(const Owned&) = delete;
    Owned& operator=(const Owned&) = delete;
};
}  // namespace gb

// Lower `slot` to `value` when smaller; concurrent lowerings of one slot keep the minimum. O(1).
void lower_to(std::uint32_t& slot, std::uint32_t value) {
    std::atomic_ref<std::uint32_t> cell(slot);
    std::uint32_t seen = cell.load(std::memory_order_relaxed);
    while (value < seen && !cell.compare_exchange_weak(seen, value, std::memory_order_relaxed)) {}
}

// y = N x on the library: rows x extent incidence from the CSR, uint64 (+, x). y must hold
// `rows` values. O(entries) host passes + the library's product.
void library_segmented_sum(const gb::Api& api, int threads, const std::vector<std::int64_t>& starts,
                           const std::vector<std::uint32_t>& columns, const std::vector<std::int64_t>& values,
                           std::vector<std::int64_t>& y) {
    const auto rows = static_cast<std::int64_t>(starts.size()) - 1;
    const auto entries = static_cast<std::int64_t>(columns.size());
    const auto extent = static_cast<gb::Index>(values.size());
    std::fill(y.begin(), y.end(), 0);
    if (!rows || !entries) return;
    std::vector<gb::Index> row_of(static_cast<std::size_t>(entries)), column_of(static_cast<std::size_t>(entries));
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1024)
    for (std::int64_t r = 0; r < rows; ++r) {
        for (std::int64_t k = starts[r]; k < starts[r + 1]; ++k) {
            row_of[static_cast<std::size_t>(k)] = static_cast<gb::Index>(r);
            column_of[static_cast<std::size_t>(k)] = columns[static_cast<std::size_t>(k)];
        }
    }
    gb::Owned incidence(api, true), x(api, false), product(api, false);
    {
        const std::vector<std::uint64_t> ones(static_cast<std::size_t>(entries), 1);
        gb::check(api.matrix_new(&incidence.handle, api.uint64_type, static_cast<gb::Index>(rows), extent), "matrix_new");
        gb::check(api.matrix_build_u64(incidence.handle, row_of.data(), column_of.data(), ones.data(),
                                   static_cast<gb::Index>(entries), api.plus_u64), "matrix_build");
    }
    std::vector<gb::Index>().swap(row_of);
    std::vector<gb::Index>().swap(column_of);
    // x as a full vector over its whole extent.
    std::vector<gb::Index> index(static_cast<std::size_t>(extent));
    std::iota(index.begin(), index.end(), gb::Index{0});
    gb::check(api.vector_new(&x.handle, api.uint64_type, extent), "vector_new");
    gb::check(api.vector_build_u64(x.handle, index.data(), reinterpret_cast<const std::uint64_t*>(values.data()), extent,
                               api.plus_u64), "vector_build");
    gb::check(api.vector_new(&product.handle, api.uint64_type, static_cast<gb::Index>(rows)), "vector_new");
    gb::check(api.mxv(product.handle, nullptr, nullptr, api.plus_times_u64, incidence.handle, x.handle, nullptr), "mxv");
    gb::Index present = 0;
    gb::check(api.vector_entries(&present, product.handle), "vector_nvals");
    std::vector<gb::Index> at(static_cast<std::size_t>(present));
    std::vector<std::uint64_t> sums(static_cast<std::size_t>(present));
    gb::check(api.vector_tuples_u64(at.data(), sums.data(), &present, product.handle), "extract_tuples");
#pragma omp parallel for num_threads(threads) schedule(static)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(present); ++i) {
        y[static_cast<std::size_t>(at[static_cast<std::size_t>(i)])] = static_cast<std::int64_t>(sums[static_cast<std::size_t>(i)]);
    }
}

// labels[v] = the smallest vertex of v's component, on the library (see the file comment).
// False when the answer fails its check (never returned then). O(rounds * (V + E)).
bool library_components(const gb::Api& api, int threads, std::int64_t vertices,
                        const std::vector<std::uint32_t>& pairs, std::vector<std::uint32_t>& labels) {
    const auto n = static_cast<std::size_t>(vertices);
    const auto edges = static_cast<std::int64_t>(pairs.size() / 2);
    std::iota(labels.begin(), labels.end(), 0u);
    if (!edges) return true;
    // The symmetric adjacency (both directions of every pair), entries 1.
    gb::Owned adjacency(api, true);
    {
        const auto entries = static_cast<std::size_t>(2 * edges);
        std::vector<gb::Index> row_of(entries), column_of(entries);
#pragma omp parallel for num_threads(threads) schedule(static)
        for (std::int64_t e = 0; e < edges; ++e) {
            const auto a = pairs[static_cast<std::size_t>(2 * e)], b = pairs[static_cast<std::size_t>(2 * e + 1)];
            row_of[static_cast<std::size_t>(2 * e)] = a;
            column_of[static_cast<std::size_t>(2 * e)] = b;
            row_of[static_cast<std::size_t>(2 * e + 1)] = b;
            column_of[static_cast<std::size_t>(2 * e + 1)] = a;
        }
        const std::vector<std::uint32_t> ones(entries, 1u);
        gb::check(api.matrix_new(&adjacency.handle, api.uint32_type, n, n), "matrix_new");
        gb::check(api.matrix_build_u32(adjacency.handle, row_of.data(), column_of.data(), ones.data(), entries,
                                   api.first_u32), "matrix_build");
    }
    std::vector<gb::Index> index(n);
    std::iota(index.begin(), index.end(), gb::Index{0});
    std::vector<std::uint32_t>& parent = labels;
    std::vector<std::uint32_t> grandparent(parent), next(n), previous(n);
    std::vector<gb::Index> hooked_at(n);
    std::vector<std::uint32_t> hooked_to(n);
    for (;;) {
        // The smallest grandparent among each vertex's neighbours: one product.
        gb::Owned in(api, false), out(api, false);
        gb::check(api.vector_new(&in.handle, api.uint32_type, n), "vector_new");
        gb::check(api.vector_build_u32(in.handle, index.data(), grandparent.data(), n, api.first_u32), "vector_build");
        gb::check(api.vector_new(&out.handle, api.uint32_type, n), "vector_new");
        gb::check(api.mxv(out.handle, nullptr, nullptr, api.min_second_u32, adjacency.handle, in.handle, nullptr), "mxv");
        gb::Index present = n;
        gb::check(api.vector_tuples_u32(hooked_at.data(), hooked_to.data(), &present, out.handle), "extract_tuples");
        // Hook each vertex's parent and the vertex itself to that minimum, then shortcut.
        std::copy(parent.begin(), parent.end(), next.begin());
#pragma omp parallel for num_threads(threads) schedule(static)
        for (std::int64_t i = 0; i < static_cast<std::int64_t>(present); ++i) {
            const auto vertex = static_cast<std::size_t>(hooked_at[static_cast<std::size_t>(i)]);
            const auto value = hooked_to[static_cast<std::size_t>(i)];
            lower_to(next[parent[vertex]], value);
            lower_to(next[vertex], value);
        }
#pragma omp parallel for num_threads(threads) schedule(static)
        for (std::int64_t v = 0; v < vertices; ++v) lower_to(next[static_cast<std::size_t>(v)], grandparent[static_cast<std::size_t>(v)]);
        parent.swap(next);
        previous.swap(grandparent);
#pragma omp parallel for num_threads(threads) schedule(static)
        for (std::int64_t v = 0; v < vertices; ++v) grandparent[static_cast<std::size_t>(v)] = parent[parent[static_cast<std::size_t>(v)]];
        if (grandparent == previous) break;
    }
    // Flatten every chain to its root (parents are never above their vertex: one ordered pass).
    for (std::size_t v = 0; v < n; ++v) parent[v] = parent[parent[v]];
    // The check: each label is a root not above its vertex, and every edge joins equal labels.
    bool consistent = true;
#pragma omp parallel for num_threads(threads) schedule(static) reduction(&& : consistent)
    for (std::int64_t v = 0; v < vertices; ++v) {
        const auto label = parent[static_cast<std::size_t>(v)];
        consistent = consistent && label <= static_cast<std::uint32_t>(v) && parent[label] == label;
    }
#pragma omp parallel for num_threads(threads) schedule(static) reduction(&& : consistent)
    for (std::int64_t e = 0; e < edges; ++e) {
        consistent = consistent && parent[pairs[static_cast<std::size_t>(2 * e)]] == parent[pairs[static_cast<std::size_t>(2 * e + 1)]];
    }
    return consistent;
}

// THE HELPER TASK. Request: op (int; -1 = open and report), threads (int), library (text), then
// the op's arrays. Answer: the op's output bytes, or the opened library's path for -1.
std::string graphblas_task(const std::string& input) {
    detail::TaskReader request(input);
    const auto op = request.scalar<int>();
    const auto threads = std::max(1, request.scalar<int>());
    const auto library = request.text();
    if (op == -1) {  // the probe answers its reason instead of failing, so the log can say why
        try {
            gb::open(library);
        } catch (const std::exception& error) {
            return std::string("!") + error.what();
        }
    }
    gb::Api& api = gb::open(library);
    gb::check(api.set_threads(gb::kThreadsField, threads), "set_threads");
    if (op == -1) {
        request.finish();
        return library;
    }
    if (op == static_cast<int>(Op::SegmentedSum)) {
        const auto starts = request.array<std::int64_t>();
        const auto columns = request.array<std::uint32_t>();
        const auto values = request.array<std::int64_t>();
        request.finish();
        if (starts.empty() || !sparse_shape(starts.data(), static_cast<std::int64_t>(starts.size()) - 1) ||
            static_cast<std::uint64_t>(starts.back()) != columns.size()) {
            throw std::invalid_argument("invalid sparse shape");
        }
        for (const auto column : columns) {
            if (column >= values.size()) throw std::invalid_argument("invalid sparse value extent");
        }
        std::vector<std::int64_t> y(starts.size() - 1);
        library_segmented_sum(api, threads, starts, columns, values, y);
        return std::string(reinterpret_cast<const char*>(y.data()), y.size() * sizeof(std::int64_t));
    }
    if (op == static_cast<int>(Op::ConnectedComponents)) {
        const auto vertices = request.scalar<std::int64_t>();
        const auto pairs = request.array<std::uint32_t>();
        request.finish();
        if (vertices < 0 || vertices > std::numeric_limits<std::uint32_t>::max() || pairs.size() % 2) {
            throw std::invalid_argument("invalid component shape");
        }
        for (const auto endpoint : pairs) {
            if (endpoint >= static_cast<std::uint64_t>(vertices)) throw std::invalid_argument("endpoint outside vertices");
        }
        std::vector<std::uint32_t> labels(static_cast<std::size_t>(vertices));
        if (!library_components(api, threads, vertices, pairs, labels)) {
            throw std::runtime_error("component labels failed their check");
        }
        return std::string(reinterpret_cast<const char*>(labels.data()), labels.size() * sizeof(std::uint32_t));
    }
    throw std::invalid_argument("operation not offered by the sparse-graph library");
}

}  // namespace

// One library request in an ordinary helper (library_backend.hpp). O(request + answer).
bool run_library_task(std::string (*task)(const std::string&), const detail::TaskWriter& request,
                      std::size_t bytes, std::string& answer, std::string& why) {
    const auto grant = std::min<std::int64_t>(DispatchScope::host_remaining(), 512ll << 20);
    if (grant < kLibraryMinimumGrant) { why = "host allowance below the library helper's minimum"; return false; }
    if (bytes > (64u << 20) || bytes > static_cast<std::uint64_t>(grant) / 3) {
        why = "library answer exceeds remaining host allowance";
        return false;
    }
    return detail::isolated_request(task, request.data, answer, why, std::max<std::size_t>(bytes, 4096), 5000,
                                    static_cast<std::uint64_t>(grant), false, false);
}

namespace {

// The caller-side proxy: identity and offers only; every operation is a helper request.
class GraphBlasBackend final : public Backend {
    BackendInfo info_;

    // Encode the common request header. O(1).
    detail::TaskWriter header(Op op, std::size_t limit) const {
        detail::TaskWriter request(limit);
        request.scalar(static_cast<int>(op));
        request.scalar(DispatchScope::threads() > 0 ? DispatchScope::threads() : 1);
        request.text(info_.library);
        return request;
    }

public:
    // Bind the proxy to one library path; nothing is opened in the caller. O(1).
    explicit GraphBlasBackend(const std::string& library) {
        info_.id = "graphblas:" + library;
        info_.device_key = "host";
        info_.api = "graphblas";
        info_.library = library;
    }
    // Borrow the identity. O(1).
    const BackendInfo& info() const override { return info_; }
    // The two sparse operations. O(1).
    bool offers(Op op) const override { return op == Op::SegmentedSum || op == Op::ConnectedComponents; }

    // y[r] = sum of x[column[k]] over row r, modulo 2^64, on the library. O(entries) transport.
    bool segmented_sum(const std::int64_t* row_start, std::int64_t rows, const std::uint32_t* column,
                       const std::int64_t* x, std::int64_t* y, std::string& why) override try {
        if (!shape_ok(sparse_shape(row_start, rows), why)) return false;
        if (!rows) return true;
        const auto entries = row_start[rows];
        std::uint64_t extent = 0;
        for (std::int64_t k = 0; k < entries; ++k) extent = std::max<std::uint64_t>(extent, std::uint64_t(column[k]) + 1);
        const auto limit = static_cast<std::size_t>(std::min<std::int64_t>(DispatchScope::host_remaining(), 512ll << 20) / 4);
        auto request = header(Op::SegmentedSum, limit);
        request.array(row_start, static_cast<std::size_t>(rows) + 1);
        request.array(column, static_cast<std::size_t>(entries));
        request.array(x, static_cast<std::size_t>(extent));
        std::string answer;
        const auto bytes = static_cast<std::size_t>(rows) * sizeof(std::int64_t);
        if (!run_library_task(graphblas_task, request, bytes, answer, why)) return false;
        if (answer.size() != bytes) { why = "library answer has the wrong size"; return false; }
        std::memcpy(y, answer.data(), bytes);
        return true;
    } catch (const std::exception& error) {
        why = error.what();
        return false;
    }

    // labels[v] = the smallest vertex of v's component, on the library. O(V + E) transport.
    bool connected_components(std::int64_t vertices, const std::uint32_t* pairs, std::int64_t edge_count,
                              std::uint32_t* labels, std::string& why) override try {
        if (vertices < 0 || vertices > std::numeric_limits<std::uint32_t>::max() || !count_fits(edge_count, 8)) {
            why = "more vertices than a uint32 label names";
            return false;
        }
        if (!vertices) return edge_count == 0 || (why = "edges without vertices", false);
        const auto limit = static_cast<std::size_t>(std::min<std::int64_t>(DispatchScope::host_remaining(), 512ll << 20) / 4);
        auto request = header(Op::ConnectedComponents, limit);
        request.scalar(vertices);
        request.array(pairs, static_cast<std::size_t>(edge_count) * 2);
        std::string answer;
        const auto bytes = static_cast<std::size_t>(vertices) * sizeof(std::uint32_t);
        if (!run_library_task(graphblas_task, request, bytes, answer, why)) return false;
        if (answer.size() != bytes) { why = "library answer has the wrong size"; return false; }
        std::memcpy(labels, answer.data(), bytes);
        return true;
    } catch (const std::exception& error) {
        why = error.what();
        return false;
    }
};

}  // namespace

// Probe the candidates in a helper (first that opens with every entry point wins). O(candidates).
std::unique_ptr<Backend> make_graphblas_backend(const std::vector<std::string>& libraries, std::string& why) {
    if (libraries.empty()) { why = "no sparse-graph library named"; return nullptr; }
    // The probe runs under the caller's DispatchScope allowance (the library image alone maps
    // close to 200 MiB, so the router grants library helpers more than its calibration cases).
    std::string reasons;
    for (const std::string& library : libraries) {
        if (library.empty()) continue;
        detail::TaskWriter request;
        request.scalar(-1);
        request.scalar(1);
        request.text(library);
        std::string answer, failure;
        if (run_library_task(graphblas_task, request, library.size(), answer, failure)) {
            if (answer == library) return std::make_unique<GraphBlasBackend>(library);
            failure = answer.size() > 1 && answer[0] == '!' ? answer.substr(1) : "unexpected probe answer";
        }
        reasons += (reasons.empty() ? "" : "; ") + library + ": " + failure;
    }
    why = reasons.empty() ? "no sparse-graph library named" : reasons;
    return nullptr;
}

// Re-create a library proxy from its identity, without probing (the caller already did). O(1).
std::unique_ptr<Backend> make_library_backend(const std::string& api, const std::string& library, std::string& why) {
    if (api == "graphblas") return std::make_unique<GraphBlasBackend>(library);
    if (api == "blas") return make_blas_proxy(library);
    why = "unknown library backend api: " + api;
    return nullptr;
}

}  // namespace davinci::machine::math
