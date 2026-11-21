# Davinci
# Copyright (C) 2026  Davinci Authors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
"""The geometry core's C++ geometry, as handles.

A SECOND EXTENSION, NOT A SECOND ENGINE. ``davinci._core`` reads, holds
the hierarchy and writes; this module holds the geometry core's compute
(``src/kernel/`` in the tree: Clipper2 booleans, selectors, edges) and nothing
reads a file through it. Its symbols are hidden: both trees define
``davinci::common`` and ``davinci::io`` names, and only the Python
entry points below leave the shared object.

NO READER, AND THE ROUTE'S OWN SIZER. The geometry core's sizer and its
path stroker were taken out of this module; :meth:`Region.sized` is the
route's own (``bridge/sizer.cpp``); what it refuses, the caller hands to
the command's interface, which refuses the call in the command's words.

A :class:`Region` OWNS one flat-engine ``PolygonSet``; an :class:`Edges`
one ``EdgeSet``. Every operation answers a new handle and never copies
geometry into Python: columns cross only when :meth:`Region.rings` or
:meth:`Edges.rows` is asked, which is what :mod:`davinci.cpproute` does
when a command without a C++ route needs the layer.

COORDINATES ARE INT64 HERE, whatever the run width: the geometry core's
polygons are Clipper2 ``Point64``. Its EDGES are int32 (the geometry core
stores them so), and an edge beyond int32 is refused, not wrapped.
"""

from cpython.buffer cimport PyBUF_WRITABLE
from cpython.ref cimport PyObject, Py_XDECREF, Py_XINCREF
from cython cimport view
from cython.operator cimport dereference as deref
from libc.stdint cimport int8_t, int32_t, int64_t, uint8_t, uint32_t, uint64_t
from libc.stdlib cimport free
from libc.string cimport memcpy
from libcpp cimport bool as cppbool
from libcpp.memory cimport shared_ptr, unique_ptr
from libcpp.string cimport string
from libcpp.utility cimport move, pair
from libcpp.vector cimport vector

import json
import logging
import os

import numpy as np

_LOG = logging.getLogger("davinci")


cdef extern from "common/types.hpp" namespace "davinci::common":
    cdef cppclass CBBox "davinci::common::BBox":
        int64_t min_x
        int64_t min_y
        int64_t max_x
        int64_t max_y
        bint is_empty() const


cdef extern from "api/edge_set.hpp" namespace "davinci::api":
    cdef cppclass CEdgeSet "davinci::api::EdgeSet":
        size_t size() const
        unique_ptr[CEdgeSet] with_angle_range(double min_val, double max_val,
                                              bint absolute) except +
        unique_ptr[CEdgeSet] with_angle_value(double value,
                                              bint absolute) except +
        unique_ptr[CEdgeSet] without_angle_range(double min_val,
                                                 double max_val,
                                                 bint absolute) except +
        unique_ptr[CEdgeSet] without_angle_value(double value,
                                                 bint absolute) except +
        unique_ptr[CEdgeSet] with_angle_preset(int32_t preset) except +
        unique_ptr[CEdgeSet] without_angle_preset(int32_t preset) except +
        unique_ptr[CEdgeSet] join(CEdgeSet& other) except +
        unique_ptr[CEdgeSet] select_by_mask(const vector[uint8_t]& keep) except +
        void drop_polygon_ids() except +


cdef extern from "io/memory_cache.hpp" namespace "davinci::io":
    size_t c_memory_caches_open "davinci::io::memory_caches_open"()


cdef extern from "api/polygon_set.hpp" namespace "davinci::api":
    cdef cppclass CPolygonSet "davinci::api::PolygonSet":
        CPolygonSet(uint32_t layer_key)
        CBBox bbox() except +
        size_t path_count() except +
        double total_area_dbu2() except +
        unique_ptr[CPolygonSet] with_holes(int64_t min_count,
                                           int64_t max_count) except +
        unique_ptr[CPolygonSet] without_holes(int64_t min_count,
                                              int64_t max_count) except +
        unique_ptr[CPolygonSet] holes() except +
        unique_ptr[CPolygonSet] non_rectilinear() except +
        unique_ptr[CPolygonSet] with_area(double min_val,
                                          double max_val) except +
        unique_ptr[CPolygonSet] with_area_ratio(double min_val,
                                                double max_val) except +
        unique_ptr[CPolygonSet] without_area_ratio(double min_val,
                                                   double max_val) except +
        unique_ptr[CPolygonSet] with_bbox_aspect_ratio(double min_val,
                                                       double max_val) except +
        unique_ptr[CPolygonSet] without_bbox_aspect_ratio(
            double min_val, double max_val) except +
        unique_ptr[CEdgeSet] ongrid(int64_t gx_dbu, int64_t gy_dbu) except +
        unique_ptr[CPolygonSet] join(CPolygonSet& other) except +
        unique_ptr[CPolygonSet] join_many(const vector[CPolygonSet*]& others,
                                          cppbool consume_inputs) except +
        bint is_merge_normalized() except +
        unique_ptr[CPolygonSet] boolean_or(CPolygonSet& other) except +
        unique_ptr[CPolygonSet] boolean_and(CPolygonSet& other) except +
        unique_ptr[CPolygonSet] boolean_not(CPolygonSet& other) except +
        unique_ptr[CPolygonSet] boolean_xor(CPolygonSet& other) except +
        unique_ptr[CPolygonSet] interacting(CPolygonSet& other,
                                            int64_t min_count,
                                            int64_t max_count) except +
        unique_ptr[CPolygonSet] interacting(CEdgeSet& other,
                                            int64_t min_count,
                                            int64_t max_count) except +
        unique_ptr[CPolygonSet] not_interacting(CPolygonSet& other,
                                                int64_t min_count,
                                                int64_t max_count) except +
        unique_ptr[CPolygonSet] not_interacting(CEdgeSet& other,
                                                int64_t min_count,
                                                int64_t max_count) except +
        unique_ptr[CPolygonSet] outside(CPolygonSet& other) except +
        unique_ptr[CPolygonSet] not_outside(CPolygonSet& other) except +
        unique_ptr[CPolygonSet] covering(CPolygonSet& other,
                                         int64_t min_count,
                                         int64_t max_count) except +
        unique_ptr[CPolygonSet] not_covering(CPolygonSet& other,
                                             int64_t min_count,
                                             int64_t max_count) except +
        unique_ptr[CEdgeSet] to_edges(int32_t mode) except +
        void ensure_merge_normalized() except +


cdef extern from "operations/corner_operation.hpp" namespace "davinci::operations":
    cdef cppclass CCornerOptions "davinci::operations::CornerOptions":
        double min_angle_deg
        double max_angle_deg
        bint absolute
        bint negative
        bint interior_angle_mode
        bint half_open_max


cdef extern from "bridge/rings.hpp" namespace "davinci::bridge":
    cdef cppclass CFlatBuildCounts "davinci::bridge::FlatBuildCounts":
        size_t polygons
        size_t points

    cdef cppclass CRingStream "davinci::bridge::RingStream":
        vector[int64_t] x
        vector[int64_t] y
        vector[int64_t] sizes

    unique_ptr[CPolygonSet] polygon_set_from_rings(
        uint32_t layer_key, const int64_t* x, const int64_t* y,
        const int64_t* sizes, size_t ring_count, cppbool merge) except + nogil
    unique_ptr[CPolygonSet] polygon_set_from_spans(
        uint32_t layer_key, const int32_t* x, const int32_t* y,
        const int64_t* sizes, size_t ring_count, uint64_t vertex_count,
        cppbool clockwise, CFlatBuildCounts* counts) except + nogil
    unique_ptr[CPolygonSet] polygon_set_from_spans(
        uint32_t layer_key, const int64_t* x, const int64_t* y,
        const int64_t* sizes, size_t ring_count, uint64_t vertex_count,
        cppbool clockwise, CFlatBuildCounts* counts) except + nogil
    unique_ptr[CPolygonSet] polygon_set_from_merged_rings(
        uint32_t layer_key, const int64_t* x, const int64_t* y,
        const int64_t* sizes, size_t ring_count,
        uint64_t vertex_count) except + nogil
    cppbool boolean_by_reach_from_spans(
        uint32_t layer_key, const int32_t* x, const int32_t* y,
        const int64_t* sizes, size_t ring_count, uint64_t vertex_count,
        cppbool clockwise, CPolygonSet& partner, int32_t op,
        uint64_t most_reached, cppbool by_outline,
        unique_ptr[CPolygonSet]& rows,
        unique_ptr[CPolygonSet]& view, cppbool& unmerged) except + nogil
    cppbool boolean_by_reach_from_spans(
        uint32_t layer_key, const int64_t* x, const int64_t* y,
        const int64_t* sizes, size_t ring_count, uint64_t vertex_count,
        cppbool clockwise, CPolygonSet& partner, int32_t op,
        uint64_t most_reached, cppbool by_outline,
        unique_ptr[CPolygonSet]& rows,
        unique_ptr[CPolygonSet]& view, cppbool& unmerged) except + nogil
    cppbool exact_area_dbu2(CPolygonSet& s, int64_t& area) except +
    int64_t ring_stream_team_count() nogil
    unique_ptr[CPolygonSet] merged_exact(CPolygonSet& s) except +
    unique_ptr[CPolygonSet] holes_exact(CPolygonSet& s) except + nogil
    void mark_subset_merged(CPolygonSet& subset, CPolygonSet& source) except +
    unique_ptr[CPolygonSet] boolean_exact(CPolygonSet& a, CPolygonSet& b,
                                          int32_t op) except +
    pair[unique_ptr[CPolygonSet], unique_ptr[CPolygonSet]] boolean_exact_split(
        CPolygonSet& a, CPolygonSet& b, int32_t op) except + nogil
    void rings_from_polygon_set(CPolygonSet& s, CRingStream& out) except +
    bint vertex_keyhole_rings_from_polygon_set(CPolygonSet& s,
                                               CRingStream& out,
                                               uint64_t max_work) except +
    void hull_and_hole_rings_from_polygon_set(CPolygonSet& s,
                                              CRingStream& out) except +
    cppbool rings_exportable(CPolygonSet& s, CFlatBuildCounts* counts) except +
    unique_ptr[CPolygonSet] with_stranded_holes_placed(CPolygonSet& s) except +
    size_t polygon_count(CPolygonSet& s) except +
    size_t ring_vertex_count "davinci::bridge::vertex_count" (CPolygonSet& s) except +
    unique_ptr[CPolygonSet] select_polygons(CPolygonSet& s,
                                            const int64_t* rows,
                                            size_t row_count) except +
    cdef enum CBoxExtent "davinci::bridge::BoxExtent":
        pass
    vector[int64_t] polygon_rows_by_extent(
        CPolygonSet& s, CBoxExtent extent, cppbool has_lo, int64_t lo,
        cppbool has_hi, int64_t hi, cppbool hi_inclusive,
        cppbool negate) except + nogil
    vector[int64_t] subset_rows(CPolygonSet& whole,
                                CPolygonSet& subset) except +
    vector[int64_t] selection_rows(CPolygonSet& whole, CPolygonSet& subset,
                                   cppbool& found) except + nogil
    vector[int64_t] polygon_rows_near(CPolygonSet& s,
                                      CPolygonSet& partner) except +
    vector[int64_t] rows_in_reach(CPolygonSet& rows, CPolygonSet& partner,
                                  int64_t reach, int64_t most,
                                  cppbool whole_clusters,
                                  int64_t sloped_reach) except +
    unique_ptr[CPolygonSet] polygons_near_partner_edges(
        CPolygonSet& s, CPolygonSet& partner, int64_t reach,
        int64_t sloped_reach, int64_t most_vertices) except + nogil
    cppbool rows_sharing_area(CPolygonSet& rows, CPolygonSet& partner,
                              cppbool negate, vector[int64_t]& out) except + nogil
    vector[int64_t] subset_edge_rows(CEdgeSet& whole,
                                     CEdgeSet& subset) except +
    void edges_from_edge_set(CEdgeSet& s, cppbool reverse,
                             vector[int32_t]& out) except +
    unique_ptr[CEdgeSet] edge_set_from_rows(uint32_t layer_key,
                                            const int64_t* rows,
                                            size_t edge_count,
                                            cppbool reverse) except +
    pair[unique_ptr[CEdgeSet], unique_ptr[CEdgeSet]] corner_edge_pairs(
        CPolygonSet& s, const CCornerOptions& options) except +


cdef extern from "bridge/sizer.hpp" namespace "davinci::bridge":
    unique_ptr[CPolygonSet] sized_exact(CPolygonSet& s, int64_t dx,
                                        int64_t dy, int32_t mode,
                                        int32_t* refusal) except + nogil
    cppbool c_set_staged_shrink \
        "davinci::bridge::set_staged_shrink"(cppbool staged)
    uint64_t c_staged_shrinks_taken \
        "davinci::bridge::staged_shrinks_taken"()
    cppbool c_set_tight_growth_reach \
        "davinci::bridge::set_tight_growth_reach"(cppbool tight)
    int32_t sized_rings_per_frame(
        uint32_t layer_key, const int32_t* x, const int32_t* y,
        const int64_t* sizes, size_t ring_count, uint64_t vertex_count,
        const int64_t* ring_frame, int64_t dx, int64_t dy, int32_t mode,
        vector[CRingStream]& answers, vector[int64_t]& frames) except +
    int32_t sized_rings_per_frame(
        uint32_t layer_key, const int64_t* x, const int64_t* y,
        const int64_t* sizes, size_t ring_count, uint64_t vertex_count,
        const int64_t* ring_frame, int64_t dx, int64_t dy, int32_t mode,
        vector[CRingStream]& answers, vector[int64_t]& frames) except +


cdef extern from "checks/distance_checks.hpp" namespace "davinci::checks":
    cdef enum CCompareOp "davinci::checks::CompareOp":
        pass

    cdef enum CFacingSide "davinci::checks::FacingSide":
        pass

    cdef enum CMetric "davinci::checks::Metric":
        pass

    cdef enum CZeroDistance "davinci::checks::ZeroDistance":
        pass

    cdef enum CNetMatch "davinci::checks::NetMatch":
        pass

    cdef cppclass CCheckOptions "davinci::checks::CheckOptions":
        CFacingSide subject_faces
        CFacingSide partner_faces
        int pool
        double rule_dbu
        double one_dbu
        cppbool different_polygons
        CMetric metric
        double angle_limit_deg
        CZeroDistance zero_distance
        int64_t min_proj_dbu
        int64_t max_proj_dbu
        cppbool with_shielding
        cppbool whole_edges
        unsigned int rect_modes
        cppbool negative
        cppbool return_source_ids
        cppbool different_properties
        CNetMatch net_match
        int threads
        cppbool debug
        cppbool split_big_subjects
        cppbool near_edge_pools
        int64_t team_min_candidates
        int64_t lane_budget_bytes
        int64_t lane_min_edges


cdef extern from "checks/lane/lane.hpp" namespace "davinci::checks::lane":
    cdef cppclass CLaneCounters "davinci::checks::lane::Counters":
        int64_t calls
        int64_t declined
        int64_t rejected_answers
        int64_t read_back_failures
        int64_t host_subjects
        int64_t device_markers
        int64_t ordered_records
        double build_seconds
        int64_t net_joins
        int64_t net_undecided
        int64_t net_host_queries
    cdef enum CLaneOp "davinci::checks::lane::Op":
        c_space "davinci::checks::lane::Op::Space"
        c_nets "davinci::checks::lane::Op::Nets"
    cppbool c_lane_configure_ops "davinci::checks::lane::configure_ops" (
        cppbool allow_cpu_device, const string& selector, int threads, string& reason) except + nogil
    cppbool c_lane_prepare "davinci::checks::lane::prepare_run" (
        const string& selector, int threads, string& reason) except + nogil
    cppbool c_lane_ready_op "davinci::checks::lane::ready" (CLaneOp op) nogil
    string c_lane_device_op "davinci::checks::lane::device_description" (CLaneOp op) nogil
    string c_lane_choice "davinci::checks::lane::choice_report" () nogil
    cppbool c_lane_configure "davinci::checks::lane::configure" (
        cppbool allow_cpu_device, string& reason) nogil
    cppbool c_lane_ready "davinci::checks::lane::ready" () nogil
    string c_lane_device "davinci::checks::lane::device_description" () nogil
    void c_lane_warning_handler "davinci::checks::lane::set_warning_handler" (
        void (*handler)(const string&) noexcept)
    CLaneCounters c_lane_counters "davinci::checks::lane::counters" () nogil


# The machine-capability probe and the resource budget (src/kernel/machine/): only
# the options cross; the records come back as JSON text (davinci.machine reads them).
cdef extern from "machine/machine_profile.hpp" namespace "davinci::machine":
    cdef cppclass CMachineProfile "davinci::machine::MachineProfile":
        pass
    cdef cppclass CProbeOptions "davinci::machine::ProbeOptions":
        cppbool accelerators
        cppbool calibrate
        cppbool calibrate_cpu_devices
        string cache_mode
        string cache_dir
        string engine_version
        vector[string] disabled_apis
        vector[string] library_overrides
        string fs_root
        int affinity_override
        int64_t calibration_bytes
    cdef cppclass CFileReadRate "davinci::machine::FileReadRate":
        int64_t file_bytes
        double resident_fraction
        cppbool cached
        int64_t bytes_read
        double mb_per_s
        double seconds
    CMachineProfile c_probe_machine "davinci::machine::probe_machine" (
        const CProbeOptions& options) nogil
    void c_refresh_live "davinci::machine::refresh_live" (
        CMachineProfile& profile, const CProbeOptions& options) nogil
    string c_profile_json "davinci::machine::to_json" (
        const CMachineProfile& profile) nogil
    cppbool c_profile_from_json "davinci::machine::from_json" (
        const string& text, CMachineProfile& profile, string& error) nogil
    string c_machine_log_line "davinci::machine::log_line" (
        const CMachineProfile& profile) nogil
    cppbool c_measure_file_read "davinci::machine::measure_file_read" (
        const string& path, int64_t nbytes, CFileReadRate& rate,
        string& error) nogil


cdef extern from "machine/resources.hpp" namespace "davinci::machine":
    cdef cppclass CResourceRequest "davinci::machine::ResourceRequest":
        int max_threads
        double max_memory_gb
        string gpu
        vector[string] gpu_devices
        double max_gpu_memory_gb
    cdef cppclass CResourceBudget "davinci::machine::ResourceBudget":
        pass
    CResourceBudget c_plan_resources "davinci::machine::plan_resources" (
        const CMachineProfile& profile, const CResourceRequest& request) nogil
    string c_budget_json "davinci::machine::to_json" (
        const CResourceBudget& budget) nogil
    string c_resource_log_lines "davinci::machine::resource_log_lines" (
        const CMachineProfile& profile, const CResourceBudget& budget) nogil


# The math interface's router and the planner's forms (machine/math.hpp, forms.hpp).
cdef extern from "machine/math.hpp" namespace "davinci::machine::math":
    cpdef enum class CReduceKind "davinci::machine::math::ReduceKind":
        Sum
        Min
        Max
    cdef cppclass CFormCost "davinci::machine::math::FormCost":
        pass
    cdef cppclass CWindowSpec "davinci::machine::math::WindowSpec":
        int64_t rows, cols, window_rows, window_cols, step_rows, step_cols
        int64_t out_rows() const
        int64_t out_cols() const
    cdef cppclass CRouterOptions "davinci::machine::math::RouterOptions":
        cppbool calibrate
        double scale
        cppbool include_cpu_devices
        vector[string] blas_libraries
        vector[string] graphblas_libraries
        string opencl_library
        string cache_path
    cdef cppclass CKeyColumn "davinci::machine::math::KeyColumn":
        const int64_t* data
        int64_t stride
    cdef cppclass CRouter "davinci::machine::math::Router":
        void arg_sort(const CKeyColumn* keys, int key_count, int64_t n, uint32_t* order,
                      string* ran_on) except + nogil
        void arg_sort_wide(const CKeyColumn* keys, int key_count, int64_t n, int64_t* order,
                           string* ran_on) except + nogil
        void set_call_grant(int threads, int64_t host_bytes)
        cppbool segmented_sum_on(const string& id, const int64_t* row_start, int64_t rows,
                                 const uint32_t* column, const int64_t* x, int64_t* y,
                                 string& why) nogil
        cppbool connected_components_on(const string& id, int64_t vertices,
                                        const uint32_t* pairs, int64_t edge_count,
                                        uint32_t* labels, string& why) nogil
        cppbool dense_gemm_on(const string& id, int64_t m, int64_t n, int64_t k,
                              const double* a, const double* b, double* c,
                              string& why) nogil
        void sort_keys(int64_t* keys, int64_t n, string* ran_on) nogil
        void exclusive_scan(const int64_t* values, int64_t* out, int64_t n,
                            string* ran_on) nogil
        int64_t reduce(const int64_t* values, int64_t n, CReduceKind kind,
                       string* ran_on) nogil
        void segmented_sum(const int64_t* row_start, int64_t rows,
                           const uint32_t* column, const int64_t* x,
                           int64_t* y, string* ran_on) nogil
        void connected_components(int64_t vertices, const uint32_t* pairs,
                                  int64_t edge_count, uint32_t* labels,
                                  string* ran_on) nogil
        void window_sum_2d(const int64_t* grid, const CWindowSpec& spec,
                           int64_t* sums, string* ran_on) nogil
        void orientation_signs(const int32_t* segments, const int32_t* points,
                               int64_t n, int8_t* signs, string* ran_on) nogil
        cppbool dense_gemm(int64_t m, int64_t n, int64_t k, const double* a,
                           const double* b, double* c, string* ran_on) nogil
        const vector[CFormCost]& costs() const
    unique_ptr[CRouter] c_make_router "davinci::machine::math::make_router" (
        const CMachineProfile& profile, const CResourceBudget& budget,
        const CRouterOptions& options) nogil
    string c_costs_json "davinci::machine::math::costs_json" (
        const vector[CFormCost]& costs) nogil
    string c_router_log_lines "davinci::machine::math::router_log_lines" (
        const CRouter& router) nogil


cdef extern from "machine/column_ops.hpp" namespace "davinci::machine::math":
    CRouter* c_active_router "davinci::machine::math::active_router"() nogil
    CRouter* c_set_active_router "davinci::machine::math::set_active_router"(CRouter* router) nogil


cdef extern from "machine/npu.hpp" namespace "davinci::machine::npu":
    cdef cppclass CNpuRuntimeStatus "davinci::machine::npu::RuntimeStatus":
        pass
    vector[CNpuRuntimeStatus] c_npu_detect "davinci::machine::npu::detect" (
        const CMachineProfile& profile, const vector[string]& search_path) nogil
    string c_npu_json "davinci::machine::npu::to_json" (
        const vector[CNpuRuntimeStatus]& runtimes) nogil
    cppbool c_npu_fp16_exact "davinci::machine::npu::window_sum_exact_fp16" (
        const int64_t* grid, const CWindowSpec& spec) nogil
    cppbool c_npu_int8_exact "davinci::machine::npu::window_sum_exact_int8" (
        const int64_t* grid, const CWindowSpec& spec) nogil


cdef extern from "machine/forms.hpp" namespace "davinci::machine":
    cdef cppclass CLaneCalibration "davinci::machine::LaneCalibration":
        pass
    cdef cppclass CFormRegistry "davinci::machine::FormRegistry":
        string to_json() const
    CLaneCalibration c_calibrate_lane "davinci::machine::calibrate_lane" (
        int threads, double scale, cppbool allow_cpu_device) nogil
    CFormRegistry c_build_forms "davinci::machine::build_forms" (
        const CResourceBudget& budget, const CRouter& router,
        const CLaneCalibration& lane) nogil
    string c_lane_json "davinci::machine::to_json" (
        const CLaneCalibration& lane) nogil


cdef extern from "bridge/distance.hpp" namespace "davinci::bridge":
    cdef cppclass CPairColumns "davinci::bridge::PairColumns":
        void* release()
        int64_t rows()
        cppbool is_wide()

    void region_distance_pairs(CPolygonSet& subject, CPolygonSet* intruder,
                               CCompareOp op, const CCheckOptions& options,
                               cppbool wide_output,
                               CPairColumns& out,
                               const vector[int64_t]* subject_nets,
                               const vector[int64_t]* intruder_nets) except + nogil

    vector[int64_t] polygon_labels_from_rings(
        CPolygonSet& region, const int64_t* x, const int64_t* y,
        const int64_t* sizes, size_t ring_count, uint64_t vertex_count,
        const int64_t* ring_labels) except + nogil

    void edge_set_distance_pairs(CEdgeSet& edges, CCompareOp op,
                                 const CCheckOptions& options,
                                 cppbool wide_output,
                                 CPairColumns& out) except + nogil

    void edge_sets_two_layer_pairs(CEdgeSet& subject, CEdgeSet& partner,
                                   CCompareOp op,
                                   const CCheckOptions& options,
                                   cppbool wide_output,
                                   CPairColumns& out) except + nogil

    cdef cppclass CKernelEdges "davinci::bridge::KernelEdges":
        int64_t count
        cppbool wide
        vector[int32_t] narrow_rows
        vector[int64_t] wide_rows
        vector[int32_t] polygon_ids

    void collect_kernel_edges(CPolygonSet& region,
                              CKernelEdges& out) except + nogil


cdef extern from "bridge/edge_clip.hpp" namespace "davinci::bridge":
    cdef enum CEdgeClipKeep "davinci::bridge::EdgeClipKeep":
        pass

    unique_ptr[CEdgeSet] clip_edges_to_region(CEdgeSet& edges,
                                              CPolygonSet& region,
                                              CEdgeClipKeep keep) except + nogil
    vector[uint64_t] edge_clip_stats "davinci::bridge::edge_clip_stats"(cppbool reset) except +


cdef extern from "bridge/edge_meet.hpp" namespace "davinci::bridge":
    unique_ptr[CEdgeSet] edges_meeting(CEdgeSet& subject, CEdgeSet& argument,
                                       cppbool keep_meeting) except + nogil
    unique_ptr[CEdgeSet] edges_meeting_region(CEdgeSet& subject,
                                              CPolygonSet& region,
                                              cppbool keep_meeting) except + nogil
    cdef enum CEdgeCover "davinci::bridge::EdgeCover":
        pass

    unique_ptr[CEdgeSet] edges_by_cover(CEdgeSet& subject, CEdgeSet& argument,
                                        CEdgeCover relation,
                                        cppbool keep_related) except + nogil


cdef extern from "bridge/edge_lines.hpp" namespace "davinci::bridge":
    size_t kMergeCheckBudgetBytes
    unique_ptr[CEdgeSet] merged_edge_set(CEdgeSet& edges,
                                         size_t check_budget_bytes) except + nogil


cdef extern from "bridge/edge_length.hpp" namespace "davinci::bridge":
    cdef cppclass CLengthWindow "davinci::bridge::LengthWindow":
        cppbool has_lo
        int64_t lo
        cppbool has_hi
        int64_t hi
        cppbool hi_inclusive
        cppbool negate
        cppbool points_live

    cppbool edge_rows_by_length(CEdgeSet& s, const CLengthWindow& window,
                                vector[int64_t]& rows) except + nogil


cdef extern from "bridge/window_area.hpp" namespace "davinci::bridge":
    cdef cppclass CWindowGrid "davinci::bridge::WindowGrid":
        int64_t ox
        int64_t oy
        int64_t nx
        int64_t ny
        int64_t sw
        int64_t sh
        int64_t px
        int64_t py

    cppbool window_twice_areas(CPolygonSet& s, const CWindowGrid& grid,
                               vector[int64_t]& twice_area) except + nogil


cdef extern from "bridge/pair_polygons.hpp" namespace "davinci::bridge":
    cppbool c_pair_polygons "davinci::bridge::pair_polygons"(
        const int64_t** cols, size_t count, int64_t e,
        vector[int64_t]& x, vector[int64_t]& y, vector[int64_t]& sizes,
        vector[uint8_t]& keep) except + nogil


cdef extern from "bridge/edge_boolean.hpp" namespace "davinci::bridge":
    cdef enum CEdgeBooleanKeep "davinci::bridge::EdgeBooleanKeep":
        pass

    unique_ptr[CEdgeSet] edge_sets_boolean(CEdgeSet& first, CEdgeSet& second,
                                           CEdgeBooleanKeep keep) except + nogil


cdef extern from "bridge/box_grid.hpp" namespace "davinci::bridge":
    size_t c_box_grid_limit "davinci::bridge::box_grid_limit"()
    size_t c_set_box_grid_limit "davinci::bridge::set_box_grid_limit"(size_t boxes)
    cppbool c_box_grid_wide_index "davinci::bridge::box_grid_wide_index"()
    cppbool c_set_box_grid_wide_index "davinci::bridge::set_box_grid_wide_index"(cppbool on)

cdef extern from "clipper2/clipper.engine.h" namespace "Clipper2Lib":
    cdef cppclass c_sweep_counts "Clipper2Lib::DavinciSweepCounts":
        uint64_t insert_steps
        uint64_t check_violations
        uint64_t maxima_pair_steps
        uint64_t owner_steps
        uint64_t prev_hot_steps
        uint64_t run_steps
    cppbool c_set_fast_sweep "Clipper2Lib::SetDavinciFastSweep"(cppbool enabled)
    cppbool c_set_sweep_checks "Clipper2Lib::SetDavinciSweepChecks"(cppbool enabled)
    cppbool c_set_sweep_counting "Clipper2Lib::SetDavinciSweepCounting"(cppbool enabled)
    c_sweep_counts c_sweep_counts_now "Clipper2Lib::GetDavinciSweepCounts"()


def _clipper_fast_sweep(enabled):
    """The sweep's fast walks on (the default) or upstream's own code; FOR TESTS ONLY.

    The vendored Clipper2's patched walks (patches 0011+) and the upstream
    code they replace are both in the build; this switches every later sweep
    between them, so a test can compare their answers byte for byte. Call it
    while no sweep runs. Returns the setting it replaces.
    """
    return bool(c_set_fast_sweep(bool(enabled)))


def _clipper_sweep_checks(enabled):
    """Check each fast walk's precondition by a full scan at every use; FOR TESTS ONLY.

    Returns the setting it replaces. Violations are counted in
    :func:`_clipper_sweep_counts`.
    """
    return bool(c_set_sweep_checks(bool(enabled)))


def _clipper_sweep_counting(enabled):
    """Let the sweeps' walk counts reach :func:`_clipper_sweep_counts`; FOR TESTS ONLY.

    Off by default: a sweep adds its counts to the process totals only while
    a test counts (this) or checks (:func:`_clipper_sweep_checks`), so a
    production run puts no shared atomic additions on every Clipper2 call.
    Returns the setting it replaces.
    """
    return bool(c_set_sweep_counting(bool(enabled)))


def _clipper_sweep_counts():
    """The sweep's walk counters (while counting or checking); FOR TESTS ONLY.

    Returns
    -------
    dict
        ``insert_steps``: active edges an edge's insertion stepped over;
        ``maxima_pair_steps``: active edges the search for a maximum's pair
        stepped over; ``owner_steps``: owner links the output records'
        cycle check and the horizontal-join pass stepped over;
        ``prev_hot_steps``: active edges the search for the previous hot
        edge stepped over, and edges numbered for its map; ``run_steps``:
        points the horizontal-join pass walked along horizontal runs, and
        points it stamped; ``check_violations``: fast-walk preconditions
        found false while the checks were on.
    """
    cdef c_sweep_counts counts = c_sweep_counts_now()
    return {"insert_steps": counts.insert_steps, "maxima_pair_steps": counts.maxima_pair_steps,
            "owner_steps": counts.owner_steps, "prev_hot_steps": counts.prev_hot_steps,
            "run_steps": counts.run_steps, "check_violations": counts.check_violations}


cdef extern from "bridge/exact.hpp" namespace "davinci::bridge":
    cppbool c_source_coverage "davinci::bridge::exact_source_coverage"(
        const int64_t* x, const int64_t* y, const int64_t* sizes, size_t rings,
        vector[int64_t]& out_x, vector[int64_t]& out_y,
        vector[int64_t]& out_sizes, vector[int64_t]& source) except + nogil
    cppbool c_ring_crosses_itself "davinci::bridge::exact_ring_crosses_itself"(
        const int64_t* x, const int64_t* y, size_t count) except +
    void c_join_at_points "davinci::bridge::exact_join_at_points"(
        const int64_t* x, const int64_t* y, const int64_t* sizes, size_t rings,
        cppbool stitch, vector[int64_t]& out_x, vector[int64_t]& out_y,
        vector[int64_t]& out_sizes) except +
    uint32_t c_set_coalesced_cluster_rings \
        "davinci::bridge::set_coalesced_cluster_rings"(uint32_t rings)
    uint32_t c_set_strip_merge_rings "davinci::bridge::set_strip_merge_rings"(
        uint32_t rings)
    uint64_t c_strip_merges_cut "davinci::bridge::strip_merges_cut_count"()
    uint64_t c_strip_merge_fallbacks \
        "davinci::bridge::strip_merge_fallbacks_count"()
    uint64_t c_strip_merge_fallback_rings \
        "davinci::bridge::strip_merge_fallback_rings_count"()
    cppbool c_set_strip_seam_fault "davinci::bridge::set_strip_seam_fault"(
        cppbool refuse)
    pair[uint32_t, uint32_t] c_set_band_merge_rings \
        "davinci::bridge::set_band_merge_rings"(uint32_t cluster_rings,
                                                uint32_t rings_per_band)
    pair[uint64_t, uint64_t] c_band_merge_counts \
        "davinci::bridge::band_merge_counts"()
    pair[uint64_t, uint64_t] c_merge_passthrough_counts \
        "davinci::bridge::merge_passthrough_counts"()
    cppbool c_set_merge_passthrough \
        "davinci::bridge::set_merge_passthrough"(cppbool enabled)
    uint64_t c_set_large_union_vertex_budget \
        "davinci::bridge::set_large_union_vertex_budget"(uint64_t vertices)
    uint32_t c_set_large_union_threads \
        "davinci::bridge::set_large_union_threads"(uint32_t threads)
    uint64_t c_set_heavy_task_vertex_budget \
        "davinci::bridge::set_heavy_task_vertex_budget"(uint64_t vertices)
    uint32_t c_set_heavy_task_threads \
        "davinci::bridge::set_heavy_task_threads"(uint32_t threads)
    pair[uint64_t, uint64_t] c_stray_hole_counts \
        "davinci::bridge::stray_hole_counts"()
    bint c_set_stray_hole_placement \
        "davinci::bridge::set_stray_hole_placement"(bint offered)
    bint c_set_flat_boolean_answers \
        "davinci::bridge::set_flat_boolean_answers"(bint enabled)
    pair[uint64_t, uint64_t] c_flat_boolean_answer_counts \
        "davinci::bridge::flat_boolean_answer_counts"()
    pair[uint64_t, uint64_t] c_boolean_task_counts \
        "davinci::bridge::boolean_task_counts"()
    pair[uint64_t, uint64_t] c_cluster_team_counts \
        "davinci::bridge::cluster_team_counts"()
    uint64_t c_cluster_cell_pair_tests_count \
        "davinci::bridge::cluster_cell_pair_tests_count"()

cdef extern from "bridge/piece_sort.hpp" namespace "davinci::bridge":
    void c_ring_pairs_sharing_area "davinci::bridge::ring_pairs_sharing_area"(
        const int64_t* ax, const int64_t* ay, const int64_t* a_sizes, size_t a_rings,
        const int64_t* bx, const int64_t* by, const int64_t* b_sizes, size_t b_rings,
        const int64_t* pair_a, const int64_t* pair_b, size_t pairs,
        uint8_t* out) except + nogil
    cppbool c_set_rightward_centre_ray \
        "davinci::bridge::set_rightward_centre_ray"(cppbool rightward)

cdef extern from "bridge/row_unique.hpp" namespace "davinci::bridge":
    size_t c_unique_sorted_rows4 "davinci::bridge::unique_sorted_rows4"(
        const int64_t* rows, size_t n, int64_t* out) except + nogil

cdef extern from "connectivity/net_components.hpp" namespace "davinci::connectivity":
    uint64_t c_prepare_team_regions "davinci::connectivity::prepare_team_regions_count"()

    cdef cppclass CRingSpan "davinci::connectivity::RingSpan":
        const void* x
        const void* y
        cppbool wide
        const int64_t* sizes
        size_t rings
        uint64_t vertices

    cdef cppclass CNetComponentStats "davinci::connectivity::NetComponentStats":
        uint64_t box_candidates
        uint64_t exact_tests
        uint64_t touching_pairs
        uint64_t indexed_rings
        uint64_t index_entries
        uint64_t peak_prepared_bytes
        uint64_t nets
        uint64_t device_joins
        double device_stack_seconds
        double device_join_seconds
        double host_join_seconds
        double prepare_seconds
        double join_seconds
        double unite_seconds

    cdef cppclass CNetLaneOptions "davinci::connectivity::NetLaneOptions":
        int64_t min_rings
        int64_t budget_bytes
        int64_t min_join_rings

    void c_net_components "davinci::connectivity::net_components"(
        const vector[CRingSpan]& layers,
        const vector[pair[uint32_t, uint32_t]]& pairs, int threads,
        int64_t* component, CNetComponentStats& stats,
        const CNetLaneOptions& lane) except + nogil


cdef extern from "connectivity/component_totals.hpp" namespace "davinci::connectivity":
    cdef cppclass CComponentRings "davinci::connectivity::ComponentRings":
        const int64_t* x
        const int64_t* y
        const int64_t* sizes
        const int64_t* comp
        size_t rings
        uint64_t vertices
        size_t components
        uint64_t band_vertices
        uint64_t batch_vertices
        const int32_t* x32
        const int32_t* y32
        const uint8_t* take

    int32_t c_component_totals "davinci::connectivity::component_totals_code"(
        const CComponentRings& rings, cppbool perimeter, int threads,
        int64_t* area, int64_t* boundary) except + nogil
    pair[uint64_t, uint64_t] c_component_totals_batches \
        "davinci::connectivity::component_totals_batches"(cppbool reset)
    void c_component_ring_split "davinci::connectivity::component_ring_split"(
        const CComponentRings& rings, int threads, uint8_t* sloped, uint8_t* near) except + nogil
    void c_merged_totals "davinci::connectivity::merged_totals"(
        const CComponentRings& rings, cppbool perimeter, int threads,
        int64_t* area, int64_t* boundary) except + nogil
    pair[uint64_t, uint64_t] c_merged_totals_batches \
        "davinci::connectivity::merged_totals_batches"(cppbool reset)
    void c_merged_totals_strips "davinci::connectivity::merged_totals_strips"(cppbool reset, uint64_t* out)


cdef extern from "omp.h":
    int omp_get_max_threads()
    void omp_set_num_threads(int)
    void omp_set_dynamic(int)


cdef extern from "malloc.h":
    int malloc_trim(size_t pad)


def set_threads(int n):
    """Set the OpenMP thread count the flat geometry runs at.

    Parameters
    ----------
    n : int
        Threads, at least one.
    """
    if n < 1:
        raise ValueError("set_threads needs at least one thread")
    omp_set_dynamic(0)
    omp_set_num_threads(n)


def max_threads():
    """The OpenMP thread count the next parallel region will use.

    Returns
    -------
    int
        ``omp_get_max_threads()``.
    """
    return omp_get_max_threads()


def trim_memory():
    """Hand freed heap back to the operating system.

    Returns
    -------
    int
        ``malloc_trim``'s answer: 1 if memory was released.
    """
    return malloc_trim(0)


def memory_caches_open():
    """The geometry core's in-memory caches open now.

    Returns
    -------
    int
        Polygon caches, edge caches and the boolean healer's buffers, one
        descriptor each. Together they take at most half of the soft
        ``RLIMIT_NOFILE``; past that, making another raises OSError and
        the route hands the call to the command's interface, which
        refuses it.
    """
    return c_memory_caches_open()


def _box_grid_limit(boxes=None):
    """The most boxes one box index of the bridge holds; FOR TESTS ONLY.

    The rectangle sort of ``&`` / ``-``, the merge's drop of rectangles
    lying inside other rows and the reach of a two-layer check each index
    boxes in a grid of 32-bit offsets, which holds at most 67,108,863 boxes.
    Above that each answers as if it had decided nothing, so the command
    still runs. A test lowers the limit to reach those answers without
    67 M boxes, and restores it afterwards.

    Parameters
    ----------
    boxes : int, optional
        The new limit (capped at the grid's own); None leaves it.

    Returns
    -------
    int
        The limit in force before this call.
    """
    if boxes is None:
        return c_box_grid_limit()
    if boxes < 0:
        raise ValueError("a box limit cannot be negative")
    return c_set_box_grid_limit(boxes)


def _box_grid_wide_index(on=None):
    """Whether a box index gives a long list of its wide boxes a grid of its own; FOR TESTS AND A/B RUNS ONLY.

    A box over 64 cells of a box index is not stamped into its cells; every
    query reads such boxes. When there are more than 64 of them -- the
    merged rows of a standard-cell layout -- they get an index of their
    own, and a query reads only those it meets, in the same order. Off,
    every query reads the whole list (the same answers, more box tests).
    Applies to indexes built after the call.

    Parameters
    ----------
    on : bool, optional
        The new setting; None leaves it.

    Returns
    -------
    bool
        The setting in force before this call.
    """
    if on is None:
        return bool(c_box_grid_wide_index())
    return bool(c_set_box_grid_wide_index(bool(on)))


def _rightward_centre_ray(rightward):
    """Read rectangle centres along the rightward ray; FOR TESTS AND A/B RUNS ONLY.

    The rectangle sorts of ``&`` / ``-`` and of a merge's raw rows place a
    rectangle no edge enters by its centre, counting a polygon's edges along
    the shortest axis ray out of that polygon's box. True switches them back
    to the rightward ray; the verdicts are the same either way.

    Parameters
    ----------
    rightward : bool
        The new setting.

    Returns
    -------
    bool
        The setting in force before this call.
    """
    return c_set_rightward_centre_ray(bool(rightward))


def _staged_shrink(staged):
    """Take large shrinks of rectilinear polygons in steps; FOR TESTS AND A/B RUNS ONLY.

    A shrink by many times a rectilinear polygon's typical width is taken
    as a ladder of smaller shrinks adding up to it (``bridge/sizer.cpp``,
    ``shrink_in_stages``), which is the same point set. False makes every
    shrink one step again.

    Parameters
    ----------
    staged : bool
        The new setting.

    Returns
    -------
    bool
        The setting in force before this call.
    """
    return c_set_staged_shrink(bool(staged))


def _staged_shrinks_taken():
    """How many shrinks this process took in steps; FOR TESTS ONLY.

    Returns
    -------
    int
        The count since the module was loaded.
    """
    return c_staged_shrinks_taken()


def _tight_growth_reach(tight):
    """Bound a growth's reach by its corner mode; FOR TESTS AND A/B RUNS ONLY.

    A growth sizes a rectangle as a rectangle when nothing another row's
    answer can reach meets it; another row's reach is taken from its
    corner mode (``bridge/sizer.cpp``, ``growth_reach``), edge by edge.
    False tests every other row's
    whole box grown by the no_limit reach, 11 offsets, as before.

    Parameters
    ----------
    tight : bool
        The new setting.

    Returns
    -------
    bool
        The setting in force before this call.
    """
    return c_set_tight_growth_reach(bool(tight))


def _coalesced_cluster_rings(rings):
    """Set the cluster size the merge coalesces rectangles from; FOR TESTS ONLY.

    The span merge (``Region.from_spans``) joins the rectangles of a cluster
    of 256 rings or more, every one a rectangle, into fewer rectangles of the
    same union before the union runs. A test lowers the size to reach that
    path with a small scene, or raises it past every cluster to merge the
    rectangles as they are, and restores it.

    Parameters
    ----------
    rings : int
        The new size (at least 2).

    Returns
    -------
    int
        The size in force before this call.
    """
    if rings < 2 or rings > 0xFFFFFFFF:
        raise ValueError("a coalescing size is between 2 and 2**32 - 1 rings")
    return c_set_coalesced_cluster_rings(rings)


def _strip_merge_rings(rings):
    """Set the cluster size the merge cuts into strips from; FOR TESTS ONLY.

    The span merge (``Region.from_spans``) unions a cluster of 32,768
    rings or more in vertical strips with exact seams, the strips in
    parallel, and glues the strips' answers along the seams. A test lowers
    the size to reach that path with a small scene, and restores it.

    Parameters
    ----------
    rings : int
        The new size (at least 2).

    Returns
    -------
    int
        The size in force before this call.
    """
    if rings < 2 or rings > 0xFFFFFFFF:
        raise ValueError("a strip merge size is between 2 and 2**32 - 1 rings")
    return c_set_strip_merge_rings(rings)


def _strip_merges_cut():
    """How many clusters the span merge has cut in strips; FOR TESTS ONLY.

    A cluster whose sloped edges leave fewer than four seams is merged in
    bands instead and is not counted, so a test tells the two apart by
    reading this before and after a merge.

    Returns
    -------
    int
        The count since the process began.
    """
    return c_strip_merges_cut()


def _strip_merge_fallbacks():
    """How many clusters the strips could not glue; FOR TESTS ONLY.

    A cluster cut in strips whose seams the glue cannot close into loops
    is merged in bands instead (the safety net) and counted here; no input
    known does so, and the tests assert that this stays unchanged. A run
    reads the same count through :func:`strip_merge_fallback_counts`.

    Returns
    -------
    int
        The count since the process began.
    """
    return c_strip_merge_fallbacks()


def _strip_seam_fault(refuse):
    """Make the strips' glue refuse every cluster; FOR TESTS ONLY.

    So that a test reaches the safety net: each cluster cut in strips is
    then merged in bands instead and counted (``_strip_merge_fallbacks``).

    Parameters
    ----------
    refuse : bool
        True to refuse, False to glue again.

    Returns
    -------
    bool
        The setting in force before this call.
    """
    return c_set_strip_seam_fault(bool(refuse))


cdef void _lane_warning(const string& message) noexcept with gil:
    """Forward one native rejection event to the engine's WARNING logger."""
    _LOG.warning("%s", message.decode(errors="replace"))


c_lane_warning_handler(_lane_warning)


def lane_configure(allow_cpu_device=False, selector=None, threads=0, deferred=False):
    """Set up the distance checks' device lane, once per process.

    Opens the OpenCL library (``libOpenCL.so.1``, at run time), picks a
    device -- a GPU or accelerator; a CPU device only when
    ``allow_cpu_device`` -- and builds the lane's kernels for it (or
    loads the binary an earlier process cached). The first call that
    finds a device decides; later calls return its verdict.

    Parameters
    ----------
    allow_cpu_device : bool, optional
        Accept an OpenCL device that runs on the host's own cores -- the
        tests use it to run the kernels on a machine without a GPU. Never
        faster than the C++ kernels, so a run does not ask for it.
    selector : str or None, optional
        Comma-separated indices, PCI addresses or name substrings. None
        reads DAVINCI_OPENCL_DEVICE; an empty string requests AUTO.
    threads : int, optional
        CPU calibration team; zero uses the OpenMP default.

    deferred : bool, optional
        Read cached measured costs without loading a driver; calls open only
        when their predicted savings repay start-up. Missing evidence stays CPU.

    Returns
    -------
    tuple
        ``(ready, reason)``: whether the lane is usable, and why not.
    """
    cdef string reason
    cdef cppbool automatic = bool(deferred)
    cdef cppbool allow = bool(allow_cpu_device)
    cdef cppbool ok
    import os
    cdef string selected = str(os.environ.get("DAVINCI_OPENCL_DEVICE", "")
                               if selector is None else selector).encode()
    cdef int team = int(threads)
    with nogil:
        if automatic:
            ok = c_lane_prepare(selected, team, reason)
        else:
            ok = c_lane_configure_ops(allow, selected, team, reason)
    return bool(ok), reason.decode(errors="replace")


def lane_ready(op=None):
    """Whether either lane, or the named space/nets lane, is configured."""
    if op is None:
        return bool(c_lane_ready())
    if op not in ("space", "nets"):
        raise ValueError("op must be 'space', 'nets' or None")
    return bool(c_lane_ready_op(c_space if op == "space" else c_nets))


def lane_device(op=None):
    """The combined device description, or one operation's device/cpu."""
    if op is None:
        return c_lane_device().decode(errors="replace")
    if op not in ("space", "nets"):
        raise ValueError("op must be 'space', 'nets' or None")
    return c_lane_device_op(c_space if op == "space" else c_nets).decode(errors="replace")


def lane_choice():
    """The C++ per-operation choice reasons and measured seconds."""
    return c_lane_choice().decode(errors="replace")


def lane_counters():
    """The device lane's counts since the process began.

    Returns
    -------
    dict
        ``calls`` (checks the lane answered), ``declined`` (checks it
        handed to the CPU pipeline whole), ``read_back_failures`` (of
        those, checks the device answered but whose rows could not be
        read back, so the CPU pipeline answered every subject), ``rejected_answers``
        (device answers whose rows failed validation and were recomputed on CPU),
        ``host_subjects`` (subject
        polygons it handed back, summed), ``device_markers`` (markers the
        device kept, summed), ``ordered_records`` (markers of one polygon
        whose shield verdict depended on which part leads, settled on the
        device), ``build_seconds`` (setting the device up and building the
        kernels, or loading their cached binary); for the net extraction's
        joins (:func:`net_components`): ``net_joins`` (joins the device
        answered), ``net_undecided`` (ring pairs of theirs the host decided)
        and ``net_host_queries`` (query rings of theirs the host searched).
    """
    cdef CLaneCounters c = c_lane_counters()
    return {"calls": c.calls, "declined": c.declined,
            "read_back_failures": c.read_back_failures,
            "rejected_answers": c.rejected_answers,
            "host_subjects": c.host_subjects,
            "device_markers": c.device_markers,
            "ordered_records": c.ordered_records,
            "build_seconds": c.build_seconds,
            "net_joins": c.net_joins,
            "net_undecided": c.net_undecided,
            "net_host_queries": c.net_host_queries}


cdef vector[string] _text_list(values):
    """A list of Python strings as a C++ vector of UTF-8 strings."""
    cdef vector[string] out
    for value in values or ():
        out.push_back(str(value).encode())
    return out


def machine_probe(*, accelerators=True, calibrate=True,
                  calibrate_cpu_devices=False, cache_mode="cached",
                  cache_dir="", engine_version="", disabled_apis=(),
                  library_overrides=(), fs_root="", affinity_override=0,
                  calibration_bytes=128 << 20):
    """Probe the machine (``src/kernel/machine/machine_profile.hpp``).

    The interpreter lock is released for the whole probe.

    Parameters
    ----------
    accelerators : bool
        Enumerate the accelerators at all; False opens no device loader.
    calibrate : bool
        Measure the calibration (CPU shapes; OpenCL device transfers).
    calibrate_cpu_devices : bool
        Calibrate OpenCL devices that run on the host's cores too.
    cache_mode : str
        ``"cached"``, ``"measure"`` or ``"skip"``.
    cache_dir : str
        The cache directory; ``""`` takes the default.
    engine_version : str
        Part of the hardware fingerprint.
    disabled_apis, library_overrides : sequence of str
        APIs not to touch; ``"<api>=<path>"`` loader overrides.
    fs_root : str
        Where /proc and /sys are read from (tests); ``""`` = the real ones.
    affinity_override : int
        Take this many CPUs as the affinity mask (tests); 0 = the real one.
    calibration_bytes : int
        The size of the calibration's copies and transfers.

    Returns
    -------
    tuple of str
        ``(profile_json, log_line)``.
    """
    cdef CProbeOptions options
    options.accelerators = bool(accelerators)
    options.calibrate = bool(calibrate)
    options.calibrate_cpu_devices = bool(calibrate_cpu_devices)
    options.cache_mode = str(cache_mode).encode()
    options.cache_dir = str(cache_dir).encode()
    options.engine_version = str(engine_version).encode()
    options.disabled_apis = _text_list(disabled_apis)
    options.library_overrides = _text_list(library_overrides)
    options.fs_root = str(fs_root).encode()
    options.affinity_override = int(affinity_override)
    options.calibration_bytes = int(calibration_bytes)
    cdef CMachineProfile profile
    cdef string text
    cdef string line
    with nogil:
        profile = c_probe_machine(options)
        text = c_profile_json(profile)
        line = c_machine_log_line(profile)
    return text.decode(errors="replace"), line.decode(errors="replace")


cdef CMachineProfile _profile_from(profile_json) except *:
    """A profile from the JSON :func:`machine_probe` returned."""
    cdef CMachineProfile profile
    cdef string error
    if not c_profile_from_json(str(profile_json).encode(), profile, error):
        raise ValueError("not a machine profile: "
                         + error.decode(errors="replace"))
    return profile


def machine_refresh(profile_json, *, fs_root="", affinity_override=0):
    """Re-read a profile's live part (CPUs, memory, cgroup).

    Returns
    -------
    tuple of str
        ``(profile_json, log_line)``.
    """
    cdef CMachineProfile profile = _profile_from(profile_json)
    cdef CProbeOptions options
    options.fs_root = str(fs_root).encode()
    options.affinity_override = int(affinity_override)
    with nogil:
        c_refresh_live(profile, options)
    return (c_profile_json(profile).decode(errors="replace"),
            c_machine_log_line(profile).decode(errors="replace"))


def machine_resources(profile_json, *, max_threads=0, max_memory_gb=0.0,
                      gpu="auto", gpu_devices=(), max_gpu_memory_gb=0.0):
    """The resource budget of a profile under a run's switches.

    See ``src/kernel/machine/resources.hpp``: 0 / empty is "not
    given"; a cap above the machine's allowance is lowered to it.

    Returns
    -------
    tuple of str
        ``(budget_json, log_lines)``.
    """
    cdef CMachineProfile profile = _profile_from(profile_json)
    cdef CResourceRequest request
    request.max_threads = int(max_threads or 0)
    request.max_memory_gb = float(max_memory_gb or 0.0)
    request.gpu = str(gpu or "auto").encode()
    request.gpu_devices = _text_list(gpu_devices)
    request.max_gpu_memory_gb = float(max_gpu_memory_gb or 0.0)
    cdef CResourceBudget budget = c_plan_resources(profile, request)
    return (c_budget_json(budget).decode(errors="replace"),
            c_resource_log_lines(profile, budget).decode(errors="replace"))


cdef class MathRouter:
    """The math interface of a run (``src/kernel/machine/math.hpp``).

    Built by :func:`machine_math_router`. Every operation takes and
    returns contiguous numpy arrays and runs on the backend the router
    chooses (falling back to the CPU when a device declines); each
    returns ``(result, backend_id)``.
    """
    cdef unique_ptr[CRouter] router
    cdef CResourceBudget budget

    def costs(self):
        """The calibrated cost of every (backend, operation) form, as JSON."""
        return c_costs_json(self.router.get().costs()).decode(errors="replace")

    def log_lines(self):
        """The run log's ``[MATH]`` lines: the backends made or not (and
        why), and per operation the backend chosen with every estimate."""
        return c_router_log_lines(deref(self.router.get())).decode(errors="replace")

    def install(self):
        """Make this the router the engine's whole-column kernels route
        through (``machine/column_ops.hpp``) until :meth:`uninstall`, or
        until this object is destroyed."""
        c_set_active_router(self.router.get())

    def uninstall(self):
        """Stop routing the kernels through this router (if it is installed)."""
        if c_active_router() == self.router.get():
            c_set_active_router(NULL)

    def installed(self):
        """Whether the kernels route through this router now."""
        return c_active_router() == self.router.get()

    def __dealloc__(self):
        if self.router.get() != NULL and c_active_router() == self.router.get():
            c_set_active_router(NULL)

    def forms(self, *, lane=True, allow_cpu_lane=False, scale=1.0):
        """The planner's form registry (``machine/forms.hpp``), as JSON.

        Parameters
        ----------
        lane : bool
            Calibrate the distance checks' OpenCL lane against the CPU
            pipeline (it is listed, uncalibrated, otherwise).
        allow_cpu_lane : bool
            Let the lane take an OpenCL device on the host's cores (tests).
        scale : float
            The lane calibration's sizes x this.

        Returns
        -------
        tuple of str
            ``(forms_json, lane_json)``.
        """
        cdef CLaneCalibration calibration
        cdef int threads = int(json.loads(c_budget_json(self.budget))["threads"])
        cdef double factor = float(scale)
        cdef cppbool allow = bool(allow_cpu_lane)
        if lane:
            with nogil:
                calibration = c_calibrate_lane(threads, factor, allow)
        cdef CFormRegistry registry = c_build_forms(
            self.budget, deref(self.router.get()), calibration)
        return (registry.to_json().decode(errors="replace"),
                c_lane_json(calibration).decode(errors="replace"))

    def sort_keys(self, keys):
        """Sorted int64 keys (a new array)."""
        cdef int64_t[::1] out = np.array(keys, dtype=np.int64, copy=True).reshape(-1)
        cdef string ran
        if out.shape[0]:
            with nogil:
                self.router.get().sort_keys(&out[0], out.shape[0], &ran)
        return np.asarray(out), ran.decode()

    def exclusive_scan(self, values):
        """Exclusive running sums (modulo 2**64) of int64 values."""
        cdef const int64_t[::1] source = np.ascontiguousarray(values, dtype=np.int64)
        cdef int64_t[::1] out = np.zeros(source.shape[0], dtype=np.int64)
        cdef string ran
        if source.shape[0]:
            with nogil:
                self.router.get().exclusive_scan(&source[0], &out[0],
                                                 source.shape[0], &ran)
        return np.asarray(out), ran.decode()

    def reduce(self, values, kind="sum"):
        """The sum (modulo 2**64), min or max of int64 values."""
        cdef const int64_t[::1] source = np.ascontiguousarray(values, dtype=np.int64)
        cdef CReduceKind which = (CReduceKind.Sum, CReduceKind.Min,
                                  CReduceKind.Max)[("sum", "min", "max").index(kind)]
        cdef string ran
        cdef int64_t result
        cdef const int64_t* data = &source[0] if source.shape[0] else NULL
        with nogil:
            result = self.router.get().reduce(data, source.shape[0], which, &ran)
        return int(result), ran.decode()

    def segmented_sum(self, row_start, column, x, backend=None):
        """Per-row sums of x over a CSR incidence (row_start, column).

        ``backend`` pins one backend id (no CPU fallback): the answer is
        ``(sums, backend)``, or ``(None, reason)`` when it declines.
        """
        cdef const int64_t[::1] starts = np.ascontiguousarray(row_start, dtype=np.int64)
        cdef const uint32_t[::1] columns = np.ascontiguousarray(column, dtype=np.uint32)
        cdef const int64_t[::1] values = np.ascontiguousarray(x, dtype=np.int64)
        cdef int64_t rows = starts.shape[0] - 1
        if rows < 0 or starts[0] != 0 or starts[rows] != columns.shape[0]:
            raise ValueError("row_start must run from 0 to len(column)")
        if columns.shape[0] and int(np.max(columns)) >= values.shape[0]:
            raise ValueError("a column indexes past x")
        cdef int64_t[::1] out = np.zeros(max(rows, 0), dtype=np.int64)
        cdef string ran
        cdef const uint32_t* column_data = &columns[0] if columns.shape[0] else NULL
        cdef const int64_t* x_data = &values[0] if values.shape[0] else NULL
        cdef string pin
        cdef cppbool answered = True
        if backend is not None:
            pin = str(backend).encode()
            if rows > 0:
                with nogil:
                    answered = self.router.get().segmented_sum_on(
                        pin, &starts[0], rows, column_data, x_data, &out[0], ran)
            return (np.asarray(out), pin.decode()) if answered else (None, ran.decode())
        if rows > 0:
            with nogil:
                self.router.get().segmented_sum(&starts[0], rows, column_data,
                                                x_data, &out[0], &ran)
        return np.asarray(out), ran.decode()

    def connected_components(self, vertices, pairs, backend=None):
        """Each vertex's component, named by its smallest vertex.

        ``backend`` pins one backend id (no CPU fallback): the answer is
        ``(labels, backend)``, or ``(None, reason)`` when it declines.
        """
        cdef const uint32_t[::1] edges = np.ascontiguousarray(pairs, dtype=np.uint32).reshape(-1)
        cdef int64_t n = int(vertices)
        if edges.shape[0] % 2 or (edges.shape[0] and int(np.max(edges)) >= n):
            raise ValueError("pairs must be (k, 2) vertex numbers below `vertices`")
        cdef uint32_t[::1] labels = np.zeros(n, dtype=np.uint32)
        cdef string ran
        cdef const uint32_t* edge_data = &edges[0] if edges.shape[0] else NULL
        cdef string pin
        cdef cppbool answered = True
        if backend is not None:
            pin = str(backend).encode()
            if n:
                with nogil:
                    answered = self.router.get().connected_components_on(
                        pin, n, edge_data, edges.shape[0] // 2, &labels[0], ran)
            return (np.asarray(labels), pin.decode()) if answered else (None, ran.decode())
        if n:
            with nogil:
                self.router.get().connected_components(
                    n, edge_data, edges.shape[0] // 2, &labels[0], &ran)
        return np.asarray(labels), ran.decode()

    def window_sum_2d(self, grid, window, step):
        """Sums of an int64 grid over every (window) placed every (step)."""
        cdef const int64_t[:, ::1] cells = np.ascontiguousarray(grid, dtype=np.int64)
        cdef CWindowSpec spec
        spec.rows = cells.shape[0]
        spec.cols = cells.shape[1]
        spec.window_rows, spec.window_cols = int(window[0]), int(window[1])
        spec.step_rows, spec.step_cols = int(step[0]), int(step[1])
        if min(spec.window_rows, spec.window_cols, spec.step_rows, spec.step_cols) < 1:
            raise ValueError("windows and steps must be positive")
        cdef int64_t[:, ::1] out = np.zeros((spec.out_rows(), spec.out_cols()), dtype=np.int64)
        cdef string ran
        if out.shape[0] and out.shape[1]:
            with nogil:
                self.router.get().window_sum_2d(&cells[0, 0], spec, &out[0, 0], &ran)
        return np.asarray(out), ran.decode()

    def orientation_signs(self, segments, points):
        """sign((b - a) x (p - a)) per (segment, point), as int8."""
        cdef const int32_t[:, ::1] s = np.ascontiguousarray(segments, dtype=np.int32).reshape(-1, 4)
        cdef const int32_t[:, ::1] p = np.ascontiguousarray(points, dtype=np.int32).reshape(-1, 2)
        if s.shape[0] != p.shape[0]:
            raise ValueError("one point per segment")
        cdef int8_t[::1] out = np.zeros(s.shape[0], dtype=np.int8)
        cdef string ran
        if s.shape[0]:
            with nogil:
                self.router.get().orientation_signs(&s[0, 0], &p[0, 0], s.shape[0],
                                                    &out[0], &ran)
        return np.asarray(out), ran.decode()

    def arg_sort(self, keys, wide=False):
        """Row indices ordered by the key columns, ties by row (ArgSort).

        ``keys`` is a sequence of 1-D int64 arrays of one length, or one
        2-D C-contiguous int64 array whose COLUMNS are the keys (read in
        place, strided -- no copy). ``wide`` returns int64 indices instead
        of uint32. Returns ``(order, backend_id)``.
        """
        cdef list views = []
        cdef vector[CKeyColumn] columns
        cdef CKeyColumn column
        cdef const int64_t[:, ::1] table
        cdef const int64_t[::1] one
        cdef int64_t n = 0
        cdef Py_ssize_t c
        if isinstance(keys, np.ndarray) and keys.ndim == 2:
            table = np.ascontiguousarray(keys, dtype=np.int64)
            views.append(table)
            n = table.shape[0]
            for c in range(table.shape[1]):
                column.data = &table[0, c] if n else NULL
                column.stride = table.shape[1]
                columns.push_back(column)
        else:
            for key in keys:
                one = np.ascontiguousarray(key, dtype=np.int64).reshape(-1)
                views.append(one)
                if columns.size() and one.shape[0] != n:
                    raise ValueError("key columns differ in length")
                n = one.shape[0]
                column.data = &one[0] if n else NULL
                column.stride = 1
                columns.push_back(column)
        if columns.size() == 0:
            raise ValueError("at least one key column")
        cdef string ran
        cdef uint32_t[::1] narrow
        cdef int64_t[::1] widened
        if wide:
            widened = np.zeros(n, dtype=np.int64)
            if n:
                with nogil:
                    self.router.get().arg_sort_wide(columns.data(), columns.size(), n, &widened[0], &ran)
            return np.asarray(widened), ran.decode()
        narrow = np.zeros(n, dtype=np.uint32)
        if n:
            with nogil:
                self.router.get().arg_sort(columns.data(), columns.size(), n, &narrow[0], &ran)
        return np.asarray(narrow), ran.decode()

    def dense_gemm(self, a, b, backend=None):
        """a @ b in float64 when provably exact, else ``(None, "")``.

        ``backend`` pins one backend id (no CPU fallback): the answer is
        ``(product, backend)``, or ``(None, reason)`` when it declines.
        """
        cdef const double[:, ::1] left = np.ascontiguousarray(a, dtype=np.float64)
        cdef const double[:, ::1] right = np.ascontiguousarray(b, dtype=np.float64)
        if left.shape[1] != right.shape[0]:
            raise ValueError("inner dimensions differ")
        cdef double[:, ::1] out = np.zeros((left.shape[0], right.shape[1]))
        cdef string ran
        cdef cppbool exact = True
        cdef string pin
        if backend is not None:
            pin = str(backend).encode()
            if left.shape[0] and right.shape[1] and left.shape[1]:
                with nogil:
                    exact = self.router.get().dense_gemm_on(
                        pin, left.shape[0], right.shape[1], left.shape[1], &left[0, 0],
                        &right[0, 0], &out[0, 0], ran)
            return (np.asarray(out), pin.decode()) if exact else (None, ran.decode())
        if left.shape[0] and right.shape[1] and left.shape[1]:
            with nogil:
                exact = self.router.get().dense_gemm(
                    left.shape[0], right.shape[1], left.shape[1], &left[0, 0],
                    &right[0, 0], &out[0, 0], &ran)
        return (np.asarray(out) if exact else None), ran.decode()


def machine_math_router(profile_json, *, max_threads=0, max_memory_gb=0.0,
                        gpu="auto", gpu_devices=(), max_gpu_memory_gb=0.0,
                        calibrate=True, scale=1.0, include_cpu_devices=False,
                        opencl_library="", blas_libraries=None, cache_path="",
                        graphblas_libraries=None, call_grant_gb=0.0):
    """The math router of a run: its backends, calibrated.

    The budget is :func:`machine_resources`' for the same switches; the
    router holds a CPU backend on its threads, an OpenCL backend per
    usable device (none with ``gpu="off"``) and a library backend for
    every optional host library that opens (``blas_libraries``,
    ``graphblas_libraries``; ``[]`` disables one, None keeps the
    defaults), each form measured at two sizes and checked against the
    CPU (``scale`` shrinks the sizes for tests). ``cache_path`` names a
    file of costs to reuse (when it covers every form these backends
    offer) or to write after calibrating. ``call_grant_gb`` is the host
    allowance a call made through this object gets (0: none, so only
    backends that need none -- the CPU -- answer).

    Returns
    -------
    MathRouter
        The router.
    """
    cdef CMachineProfile profile = _profile_from(profile_json)
    cdef CResourceRequest request
    request.max_threads = int(max_threads or 0)
    request.max_memory_gb = float(max_memory_gb or 0.0)
    request.gpu = str(gpu or "auto").encode()
    request.gpu_devices = _text_list(gpu_devices)
    request.max_gpu_memory_gb = float(max_gpu_memory_gb or 0.0)
    cdef CRouterOptions options
    options.calibrate = bool(calibrate)
    options.scale = float(scale)
    options.include_cpu_devices = bool(include_cpu_devices)
    options.opencl_library = str(opencl_library).encode()
    options.cache_path = os.fsencode(cache_path)
    if blas_libraries is not None:
        options.blas_libraries = _text_list(blas_libraries)
    if graphblas_libraries is not None:
        options.graphblas_libraries = _text_list(graphblas_libraries)
    cdef MathRouter router = MathRouter.__new__(MathRouter)
    router.budget = c_plan_resources(profile, request)
    with nogil:
        router.router = c_make_router(profile, router.budget, options)
    cdef int grant_threads = int(json.loads(c_budget_json(router.budget))["threads"])
    router.router.get().set_call_grant(grant_threads, int(float(call_grant_gb or 0.0) * (1 << 30)))
    return router


def machine_npu_runtimes(profile_json, search_path=()):
    """The NPU runtimes of a profiled machine (``machine/npu.hpp``), as JSON.

    Detection only looks for each runtime's library file; no vendor code
    is loaded. ``search_path`` adds folders to search.
    """
    cdef CMachineProfile profile = _profile_from(profile_json)
    cdef vector[string] folders = _text_list(search_path)
    return c_npu_json(c_npu_detect(profile, folders)).decode(errors="replace")


def npu_window_sum_exact(grid, window, step):
    """Whether an NPU window sum over `grid` would be exact.

    Returns
    -------
    tuple of bool
        ``(fp16_output, int8_input_int32_output)``: the two proofs of
        ``machine/npu.hpp`` on this input.
    """
    cdef const int64_t[:, ::1] cells = np.ascontiguousarray(grid, dtype=np.int64)
    cdef CWindowSpec spec
    spec.rows = cells.shape[0]
    spec.cols = cells.shape[1]
    spec.window_rows, spec.window_cols = int(window[0]), int(window[1])
    spec.step_rows, spec.step_cols = int(step[0]), int(step[1])
    if cells.shape[0] == 0 or cells.shape[1] == 0:
        return True, True
    return (bool(c_npu_fp16_exact(&cells[0, 0], spec)),
            bool(c_npu_int8_exact(&cells[0, 0], spec)))


def machine_file_read(path, nbytes=32 << 20):
    """Page-cache residency and a quick sequential-read rate of a file.

    Returns
    -------
    dict
        ``file_bytes``, ``resident_fraction``, ``cached`` (the measured
        range was already in memory, so nothing was read), ``bytes_read``,
        ``mb_per_s``, ``seconds``.

    Raises
    ------
    OSError
        The file cannot be opened or mapped.
    """
    cdef CFileReadRate rate
    cdef string error
    cdef string name = os.fsencode(path)
    cdef int64_t want = int(nbytes)
    cdef cppbool ok
    with nogil:
        ok = c_measure_file_read(name, want, rate, error)
    if not ok:
        raise OSError(error.decode(errors="replace"))
    return {"file_bytes": rate.file_bytes,
            "resident_fraction": rate.resident_fraction,
            "cached": bool(rate.cached), "bytes_read": rate.bytes_read,
            "mb_per_s": rate.mb_per_s, "seconds": rate.seconds}


def strip_merge_fallback_counts():
    """The clusters the strips could not glue, and their rings, in all.

    The safety net answers such a cluster right (it is merged in bands
    instead) but at a cost: on a metal layer of 1.6 M rings the bands took
    over ten times the strips' wall time and twice their added memory. So
    a run reports it: each
    merge that took it logs a warning (``_warn_if_strips_fell_back``)
    and the C++ route's exit summary prints these totals
    (``davinci.cpproute``).

    Returns
    -------
    tuple of int
        ``(clusters, rings)`` since the process began; ``(0, 0)`` on every
        input known so far.
    """
    return c_strip_merge_fallbacks(), c_strip_merge_fallback_rings()


cdef int _warn_if_strips_fell_back(uint64_t clusters_before,
                                   uint64_t rings_before,
                                   size_t stream_rings) except -1:
    """Warn when a span merge just fell back from the strips to the bands.

    Parameters
    ----------
    clusters_before, rings_before : int
        :func:`strip_merge_fallback_counts` read just before the merge.
    stream_rings : int
        The rings of the stream merged, for the message.

    Returns
    -------
    int
        0; a WARNING on the ``davinci`` logger when the counters rose. The
        counters are process-wide, so a merge running beside this one on
        another thread may be counted in this one's warning.
    """
    cdef uint64_t clusters = c_strip_merge_fallbacks() - clusters_before
    if clusters == 0:
        return 0
    cdef uint64_t rings = c_strip_merge_fallback_rings() - rings_before
    _LOG.warning(
        "strip merge: %d cluster(s) of %d rings in all (of a %d-ring stream) "
        "could not be glued along the strips' seams and were merged in bands "
        "instead. The answer stands, but that merge is several times slower "
        "and takes about twice the memory. This is an engine fault: please "
        "report it with the layout.", clusters, rings, stream_rings)
    return 0


def _band_merge_rings(cluster_rings, rings_per_band):
    """Set the sizes of the merge's bands; FOR TESTS ONLY.

    The span merge (``Region.from_spans``) unions a cluster of 131,072 rings
    or more that the strips do not take (the strips' size is lower, so a
    cluster whose sloped edges leave too few seams) in bands of 16,384 rings
    cut in the order of the rings' box centres, the bands in parallel, and
    merges the bands' answers once more. A test lowers both to reach that path with a
    small scene, and restores them.

    Parameters
    ----------
    cluster_rings : int
        The cluster size the bands start from (at least 2).
    rings_per_band : int
        The rings per band (at least 1).

    Returns
    -------
    tuple of int
        ``(cluster_rings, rings_per_band)`` in force before this call.
    """
    for name, value, low in (("cluster", cluster_rings, 2),
                             ("band", rings_per_band, 1)):
        if value < low or value > 0xFFFFFFFF:
            raise ValueError(f"a {name} size is between {low} and 2**32 - 1 "
                             f"rings")
    cdef pair[uint32_t, uint32_t] old = c_set_band_merge_rings(
        cluster_rings, rings_per_band)
    return old.first, old.second


def _band_merge_counts():
    """What the span merge's bands have done; FOR TESTS ONLY.

    Returns
    -------
    tuple of int
        ``(merges, cuts_moved)`` since the process began: the clusters merged
        in two bands or more, and the band cuts moved forward so that a
        polygon's hull and its holes (``Region.hull_and_hole_rings``) were
        unioned in one band.
    """
    cdef pair[uint64_t, uint64_t] counts = c_band_merge_counts()
    return counts.first, counts.second


def _merge_passthrough_counts():
    """What the exact merge's pass-through has done; FOR TESTS ONLY.

    Returns
    -------
    tuple of int
        ``(merges, rows)`` since the process began: the merges that passed
        lone rectangles through (a positive axis-aligned rectangle whose box
        meets no other row's box, copied into the answer at its own place)
        and how many rows they passed.
    """
    cdef pair[uint64_t, uint64_t] counts = c_merge_passthrough_counts()
    return counts.first, counts.second


def _merge_passthrough(enabled):
    """Let lone rectangles pass through the exact merge (the default) or not; FOR TESTS ONLY.

    Returns
    -------
    bool
        The setting it replaces. Call it while no merge runs.
    """
    return bool(c_set_merge_passthrough(bool(enabled)))


def _large_union_vertex_budget(vertices):
    """Set how many input vertices the merge's large unions hold at once; FOR TESTS ONLY.

    The span merge (``Region.from_spans``) starts a union of a cluster of
    1,024 rings or more, or a banded cluster's last pass, only while the
    input vertices of the large unions running plus its own stay within this
    budget (4,194,304 unless changed), or when none runs. A test lowers it to
    reach the waits with a small scene, and restores it.

    Parameters
    ----------
    vertices : int
        The new budget (at least 1).

    Returns
    -------
    int
        The budget in force before this call.
    """
    if vertices < 1 or vertices > 0xFFFFFFFFFFFFFFFF:
        raise ValueError("a vertex budget is between 1 and 2**64 - 1")
    return c_set_large_union_vertex_budget(vertices)


def _large_union_threads(threads):
    """Set how many of the merge's threads take its large unions; FOR TESTS ONLY.

    The span merge's cluster loop gives the unions of clusters of 1,024
    rings or more, and the banded clusters' last passes, only to its first
    threads (the whole team by default, represented by 2**32 - 1); the
    vertex budget bounds concurrent input. A test can restrict the workers
    and restores the previous limit afterwards.

    Parameters
    ----------
    threads : int
        The new count (at least 1).

    Returns
    -------
    int
        The count in force before this call.
    """
    if threads < 1 or threads > 0xFFFFFFFF:
        raise ValueError("a thread count is between 1 and 2**32 - 1")
    return c_set_large_union_threads(threads)


def _heavy_task_vertex_budget(vertices):
    """Set how many listed vertices the exact booleans' heavy tasks hold at once; FOR TESTS ONLY.

    An exact boolean (``boolean_split``, a merge) runs its tasks in parallel,
    the largest first. A task listing more than budget / (2 x threads)
    vertices is heavy: it starts only while the vertices of the heavy tasks
    running plus its own stay within this budget (16,777,216 unless changed),
    or when none runs. The answer is the same under any budget. A test lowers
    it to reach the waits with a small scene, and restores it.

    Parameters
    ----------
    vertices : int
        The new budget (at least 1).

    Returns
    -------
    int
        The budget in force before this call.
    """
    if vertices < 1 or vertices > 0xFFFFFFFFFFFFFFFF:
        raise ValueError("a vertex budget is between 1 and 2**64 - 1")
    return c_set_heavy_task_vertex_budget(vertices)


def _heavy_task_threads(threads):
    """Set how many of an exact boolean's threads take its heavy tasks; FOR TESTS ONLY.

    The exact boolean's task loop gives its heavy tasks (see
    ``_heavy_task_vertex_budget``) only to its first threads (4 unless
    changed); the others run the light tasks. A test changes it to run the
    heavy tasks on one thread or on all, and restores it.

    Parameters
    ----------
    threads : int
        The new count (at least 1).

    Returns
    -------
    int
        The count in force before this call.
    """
    if threads < 1 or threads > 0xFFFFFFFF:
        raise ValueError("a thread count is between 1 and 2**32 - 1")
    return c_set_heavy_task_threads(threads)


def _stray_hole_counts():
    """What the exact union did with misfiled holes; FOR TESTS ONLY.

    Returns
    -------
    tuple of int
        ``(placed, dropped)`` since the process began: the top-level rings
        of negative area in Clipper2's answer tree that were kept as holes
        of the material covering them, and those dropped as loops the
        rounding of a crossing turned inside out.
    """
    cdef pair[uint64_t, uint64_t] counts = c_stray_hole_counts()
    return counts.first, counts.second


def _set_stray_hole_placement(offered):
    """Offer misfiled holes for placement, or drop them all; FOR TESTS ONLY.

    Parameters
    ----------
    offered : bool
        True (the default) keeps a top-level ring of negative area as a
        hole of the material covering it; False drops every such ring, as
        the union's tree reading did before it placed them.

    Returns
    -------
    bool
        The setting replaced. Call it while no merge runs.
    """
    return c_set_stray_hole_placement(bool(offered))


def _set_flat_boolean_answers(enabled):
    """Let a big ``and`` / ``not`` read Clipper2's flat answer; FOR TESTS ONLY.

    Parameters
    ----------
    enabled : bool
        True (the default) reads a big task's hole-free answer as flat
        paths, each its own polygon; False always reads Clipper2's tree,
        as before -- the rows are the same either way, which is what a
        test compares.

    Returns
    -------
    bool
        The setting replaced. Call it while no boolean runs.
    """
    return c_set_flat_boolean_answers(bool(enabled))


def _flat_boolean_answer_counts():
    """How big ``and`` / ``not`` tasks were read; FOR TESTS ONLY.

    Returns
    -------
    tuple of int
        ``(flat, again_as_tree)`` since the process began: the tasks whose
        hole-free answer was read as flat paths, and those whose answer had
        a hole and was computed again as a tree.
    """
    cdef pair[uint64_t, uint64_t] counts = c_flat_boolean_answer_counts()
    return counts.first, counts.second


def _boolean_task_counts():
    """The exact booleans' work; FOR TESTS ONLY.

    Returns
    -------
    tuple of int
        ``(tasks, vertices)`` since the process began: the tasks that
        reached a polygon-clipping pass other than a plain merge's, and the
        vertices their passes were given.
    """
    cdef pair[uint64_t, uint64_t] counts = c_boolean_task_counts()
    return counts.first, counts.second


def _net_prepare_team_regions():
    """Passes of the net join's layer preparation long enough for a team; FOR TESTS ONLY.

    Returns
    -------
    int
        Since the process began, counted by the grain alone (one thread per
        65,536 rings, so from 131,072), whatever threads the process has: a
        small layer's preparation counts none.
    """
    return c_prepare_team_regions()


def _cluster_team_counts():
    """Ring clustering on a thread team; FOR TESTS ONLY.

    Returns
    -------
    tuple of int
        ``(calls, regions)`` since the process began: the clusterings of
        more than 2,048 boxes, and the thread-team regions they opened
        (one each).
    """
    cdef pair[uint64_t, uint64_t] counts = c_cluster_team_counts()
    return counts.first, counts.second


def _cluster_cell_pair_tests():
    """The box pairs the ring clustering tested inside its grid's cells since the process began; FOR TESTS ONLY.

    Returns
    -------
    int
        One per pair of boxes stamped into one cell.
    """
    return c_cluster_cell_pair_tests_count()


def source_coverage(x, y, sizes):
    """Prepare per-source nonzero coverage entirely in the native kernel.

    Returns
    -------
    tuple or None
        Replacement x, y, sizes, source indices, or None for ordinary rings.
        Keyhole holes stay within their source row. Each source counts once.
    """
    xs, ys, ss = _stream(x, y, sizes)
    cdef const int64_t[::1] vx = np.ascontiguousarray(xs, dtype=np.int64)
    cdef const int64_t[::1] vy = np.ascontiguousarray(ys, dtype=np.int64)
    cdef const int64_t[::1] sz = ss
    cdef int64_t dummy = 0
    cdef const int64_t* px = &vx[0] if vx.shape[0] else &dummy
    cdef const int64_t* py = &vy[0] if vy.shape[0] else &dummy
    cdef const int64_t* ps = &sz[0] if sz.shape[0] else &dummy
    cdef vector[int64_t] ox, oy, ns, source
    cdef cppbool changed
    with nogil:
        changed = c_source_coverage(px, py, ps, sz.shape[0], ox, oy, ns, source)
    if not changed:
        return None
    return _copy64(ox), _copy64(oy), _copy64(ns), _copy64(source)


def _ring_crosses_itself(x, y):
    """Whether one closed ring crosses itself; FOR TESTS ONLY.

    The span merge's own test (``bridge::exact_ring_crosses_itself``): true
    when the ring's winding number can leave {0, s} for one sign s -- two
    of its edges cross, or two passes through one point or the two ends of
    a stretch it runs back over leave on opposite sides (or the test does
    not decide: three passes through one point, an overlap running the
    same way). A ring that only touches itself (a keyhole's cut line, a
    spike, a vertex resting on its own edge) is false, and a false ring
    winds 0 or s around every point off it.

    Parameters
    ----------
    x, y : array_like
        The ring's vertices, integers within +-2**60; the ring closes by
        itself (a repeated closing point is allowed).

    Returns
    -------
    bool
    """
    xs = np.ascontiguousarray(_integers("x", x, 1), dtype=np.int64)
    ys = np.ascontiguousarray(_integers("y", y, 1), dtype=np.int64)
    if xs.shape[0] != ys.shape[0]:
        raise ValueError(f"ring: x and y have {xs.shape[0]} and {ys.shape[0]} vertices")
    if xs.size and max(int(np.abs(xs).max()), int(np.abs(ys).max())) > _COORDINATE_LIMIT:
        raise OverflowError("ring: a coordinate is beyond +-2**60")
    cdef const int64_t[::1] px = xs
    cdef const int64_t[::1] py = ys
    cdef int64_t dummy = 0
    return bool(c_ring_crosses_itself(&px[0] if px.shape[0] else &dummy,
                                      &py[0] if py.shape[0] else &dummy,
                                      <size_t>px.shape[0]))


def _join_at_points(x, y, sizes, stitch=True):
    """Merged rings joined where they touch, as every merge joins its union's answer; FOR TESTS ONLY.

    The merges' own last step (``bridge::exact_join_at_points``): with
    ``stitch``, rings touching at a point stitched first (as for an answer
    of several outers); then each edge split where a vertex lies strictly
    inside it, and the boundary walked so that material touching at a point
    is one polygon and an empty region it encloses a hole (an answer of one
    outer takes only these). A merge reaches it only with what its union
    answered; this hands it rings the union rarely draws (two rings
    overlapping along a line), so a test can hold each case to its answer.

    Parameters
    ----------
    x, y, sizes : array_like
        A checked ring stream (``_stream``): ring r is the next
        ``sizes[r]`` points, wound with the material on its left -- an
        outer counter-clockwise, a hole clockwise.
    stitch : bool
        Stitch rings touching at a point before the split.

    Returns
    -------
    tuple of numpy.ndarray
        ``(x, y, sizes)`` int64: the joined rings, wound the same way.
    """
    xs, ys, ss = _stream(x, y, sizes)
    cdef const int64_t[::1] px = xs
    cdef const int64_t[::1] py = ys
    cdef const int64_t[::1] ps = ss
    cdef int64_t dummy = 0
    cdef vector[int64_t] out_x, out_y, out_sizes
    c_join_at_points(&px[0] if px.shape[0] else &dummy, &py[0] if py.shape[0] else &dummy,
                     &ps[0] if ps.shape[0] else &dummy, <size_t>ps.shape[0], bool(stitch), out_x, out_y,
                     out_sizes)
    # A test's few rings: copied through Python lists.
    return (np.array(out_x, dtype=np.int64), np.array(out_y, dtype=np.int64),
            np.array(out_sizes, dtype=np.int64))

def ring_pairs_sharing_area(ax, ay, a_sizes, bx, by, b_sizes, pair_a, pair_b):
    """Per pair of rings, whether they share area under the reference's grid rule.

    ``bridge::ring_pairs_sharing_area``: the area test of
    :meth:`Region.rows_sharing_area` -- the reference tool's rule, where
    crossings off the grid are rounded onto it and the edges near them
    bent -- for one receiver ring against one partner ring at a time.

    Parameters
    ----------
    ax, ay, a_sizes : array_like
        The receivers' ring stream: vertices, and vertices per ring.
    bx, by, b_sizes : array_like
        The partners' ring stream.
    pair_a, pair_b : array_like
        Ring positions, one pair per entry, int64.

    Returns
    -------
    numpy.ndarray
        uint8 per pair: 1 the two share area, 0 they do not, 2 undecided
        (the receiver is not rectilinear or has more than 256 edges, or a
        ring is degenerate): the caller's own answer stands.

    Raises
    ------
    ValueError
        For columns of unequal lengths, sizes that do not tile them, or a
        negative size.
    IndexError
        For a pair naming no ring.
    """
    cols = [np.ascontiguousarray(_integers(name, c, 1), dtype=np.int64)
            for name, c in (("ax", ax), ("ay", ay), ("a_sizes", a_sizes),
                            ("bx", bx), ("by", by), ("b_sizes", b_sizes),
                            ("pair_a", pair_a), ("pair_b", pair_b))]
    xa, ya, sa, xb, yb, sb, pa, pb = cols
    for x, y, s, side in ((xa, ya, sa, "receiver"), (xb, yb, sb, "partner")):
        if x.shape[0] != y.shape[0] or int(s.sum()) != x.shape[0]:
            raise ValueError(f"ring pairs: the {side} stream's columns do not tile")
        if x.size and max(int(np.abs(x).max()), int(np.abs(y).max())) > _COORDINATE_LIMIT:
            raise OverflowError(f"ring pairs: a {side} coordinate is beyond +-2**60")
    if pa.shape[0] != pb.shape[0]:
        raise ValueError("ring pairs: pair_a and pair_b differ in length")
    out = np.empty(pa.shape[0], dtype=np.uint8)
    if not pa.shape[0]:
        return out
    cdef int64_t dummy = 0
    cdef const int64_t[::1] vxa = xa
    cdef const int64_t[::1] vya = ya
    cdef const int64_t[::1] vsa = sa
    cdef const int64_t[::1] vxb = xb
    cdef const int64_t[::1] vyb = yb
    cdef const int64_t[::1] vsb = sb
    cdef const int64_t[::1] vpa = pa
    cdef const int64_t[::1] vpb = pb
    cdef uint8_t[::1] vout = out
    cdef const int64_t* p_xa = &vxa[0] if vxa.shape[0] else &dummy
    cdef const int64_t* p_ya = &vya[0] if vya.shape[0] else &dummy
    cdef const int64_t* p_sa = &vsa[0] if vsa.shape[0] else &dummy
    cdef const int64_t* p_xb = &vxb[0] if vxb.shape[0] else &dummy
    cdef const int64_t* p_yb = &vyb[0] if vyb.shape[0] else &dummy
    cdef const int64_t* p_sb = &vsb[0] if vsb.shape[0] else &dummy
    cdef size_t na = <size_t>vsa.shape[0]
    cdef size_t nb = <size_t>vsb.shape[0]
    cdef size_t npairs = <size_t>vpa.shape[0]
    with nogil:
        c_ring_pairs_sharing_area(p_xa, p_ya, p_sa, na, p_xb, p_yb, p_sb, nb,
                                  &vpa[0], &vpb[0], npairs, &vout[0])
    return out


def net_components(streams, pairs, int threads=0, int64_t lane_min_rings=0,
                   int64_t lane_budget=0, int64_t lane_min_join_rings=16384):
    """Label every ring of a layer stack with its net, in C++.

    Parameters
    ----------
    streams : sequence of tuple
        One ``(x, y, sizes)`` ring stream per layer, in registration
        order: x and y int32 or int64 (one width per layer, read in
        place), sizes the int64 vertex count per ring. Ring ``i`` of layer
        ``k`` is global ring ``sum(rings of layers < k) + i``.
    pairs : iterable of tuple
        The conducting layer pairs: ``(k, k)`` for a layer's own touches,
        ``(a, b)`` for a declared connection.
    threads : int, optional
        The OpenMP team; 0 is the runtime's current setting.
    lane_min_rings : int, optional
        With a configured device lane (:func:`lane_configure`), a stack of
        at least this many rings runs its joins on the device (the labels
        are the same); 0, the default, keeps every join on the host.
    lane_budget : int, optional
        Host bytes the device's transfers may pin (at least 32 MiB).
    lane_min_join_rings : int, optional
        On the device, a join of fewer rings (both sides) still runs on the
        host, where it is faster; 0 sends every join to the device (tests).

    Returns
    -------
    numpy.ndarray
        int64 per global ring: its net, dense from 0, numbered in the
        order of each net's smallest global ring. Equal values are one
        net.
    dict
        What the extraction did: ``nets`` (the net count),
        ``box_candidates``, ``exact_tests``, ``touching_pairs``,
        ``indexed_rings``, ``index_entries``, ``peak_prepared_bytes``,
        ``device_joins`` (joins the device answered; the candidate and test
        counts then cover the host's part only), and where the time went:
        ``device_stack_seconds`` (preparing and uploading the stack),
        ``device_join_seconds`` (the device's joins) and
        ``host_join_seconds`` (the rest of the joins); of the host's part,
        ``prepare_seconds`` (the layers' boxes, trees and edge indexes),
        ``join_seconds`` (the parallel searches and the unions they make) and
        ``unite_seconds`` (flattening the forest after each host join).

    Raises
    ------
    TypeError
        For columns that are not integers, or x and y of two widths.
    ValueError
        For columns of two lengths, a negative size, or sizes that do
        not add up to the vertex count.
    OverflowError
        For 2**32 rings or more over the stack, a coordinate beyond
        +-2**60 (the geometry core's range), or an edge-indexed ring of
        more than 2**32 / 8 vertices.
    IndexError
        For a pair that names a layer past the stack.

    Notes
    -----
    Two rings conduct when they share a point (a crossing, a touch, a
    shared corner, one inside the other) and are on one layer or on a
    declared pair; a net is a connected component of that relation
    (``src/kernel/connectivity/net_components.hpp``). Each layer is
    prepared once (a box tree, an edge index per large ring; about 54
    bytes per ring) just before its first join and released after its
    last, and each pair is one parallel join; the cross joins run in
    stack order, so a chain stack holds two layers prepared at a time.
    The caller's arrays are held for the call and read in place; the
    answer is the only array allocated here.
    """
    cdef vector[CRingSpan] spans
    cdef vector[pair[uint32_t, uint32_t]] links
    cdef CRingSpan span
    cdef CNetComponentStats stats
    cdef CNetLaneOptions lane
    cdef const int32_t[::1] x32
    cdef const int32_t[::1] y32
    cdef const int64_t[::1] x64
    cdef const int64_t[::1] y64
    cdef const int64_t[::1] ss
    cdef int64_t[::1] out
    cdef int64_t total = 0
    cdef int64_t dummy = 0
    cdef int64_t* dest = &dummy
    held = []
    for x, y, sizes in streams:                       # loop-ok: layers
        xs = _integers("x", x, 1)
        ys = _integers("y", y, 1)
        if xs.shape[0] != ys.shape[0]:
            raise ValueError(f"ring stream: x and y have {xs.shape[0]} and "
                             f"{ys.shape[0]} vertices")
        if xs.size and xs.dtype != ys.dtype:
            raise TypeError(f"ring stream: x and y share one width, "
                            f"not {xs.dtype} and {ys.dtype}")
        wide = not (xs.size and xs.dtype == np.int32)
        xs = np.ascontiguousarray(xs, dtype=np.int64 if wide else np.int32)
        ys = np.ascontiguousarray(ys, dtype=xs.dtype)
        # THE COORDINATES ARE BOUNDED, as in ``_stream``: the kernel takes
        # box heights and coordinate differences in int64, which a span past
        # 2**63 wraps (a ring from y = -3 * 2**61 to 3 * 2**61 once wrote past
        # its edge index). An int32 column is inside the bound by its type.
        if wide:
            for name, column in (("x", xs), ("y", ys)):  # loop-ok: two columns
                if column.size and (int(column.min()) < -_COORDINATE_LIMIT
                                    or int(column.max()) > _COORDINATE_LIMIT):
                    raise OverflowError(
                        f"net_components: a {name} coordinate beyond "
                        f"+-2**60, the geometry core's range")
        sz = np.ascontiguousarray(_integers("sizes", sizes, 1), dtype=np.int64)
        if sz.size and int(sz.min()) < 0:
            raise ValueError("ring stream: a negative ring size")
        # every size at most the vertex count first, so the sum below is
        # exact unless the ring count itself is past 2**63 / vertices; the
        # C++ side checks the running sum against what is left as well
        if sz.size and int(sz.max()) > xs.shape[0]:
            raise ValueError(f"ring stream: a ring of {int(sz.max())} "
                             f"vertices, the columns hold {xs.shape[0]}")
        if int(sz.sum()) != xs.shape[0]:
            raise ValueError(f"ring stream: the sizes add up to "
                             f"{int(sz.sum())} vertices, the columns hold "
                             f"{xs.shape[0]}")
        held.append((xs, ys, sz))
        span.wide = wide
        span.rings = <size_t>sz.shape[0]
        span.vertices = <uint64_t>xs.shape[0]
        span.x = NULL
        span.y = NULL
        span.sizes = NULL
        if xs.shape[0]:
            if wide:
                x64 = xs
                y64 = ys
                span.x = <const void*>&x64[0]
                span.y = <const void*>&y64[0]
            else:
                x32 = xs
                y32 = ys
                span.x = <const void*>&x32[0]
                span.y = <const void*>&y32[0]
        if sz.shape[0]:
            ss = sz
            span.sizes = &ss[0]
        spans.push_back(span)
        total += sz.shape[0]
    n_layers = len(held)
    for a, b in pairs:                                # loop-ok: declarations
        if not (0 <= a < n_layers and 0 <= b < n_layers):
            raise IndexError(f"net_components: the pair ({a}, {b}) names a "
                             f"layer past the {n_layers} given")
        links.push_back(pair[uint32_t, uint32_t](<uint32_t>a, <uint32_t>b))
    if total >= (1 << 32) - 1:
        raise OverflowError(f"net_components: {total} rings, past the 2**32 "
                            f"one extraction labels")
    component = np.empty(total, dtype=np.int64)
    if total:
        out = component
        dest = &out[0]
    lane.min_rings = max(lane_min_rings, 0)
    lane.budget_bytes = max(lane_budget, 0)
    lane.min_join_rings = max(lane_min_join_rings, 0)
    with nogil:
        c_net_components(spans, links, threads, dest, stats, lane)
    del held
    return component, {"nets": stats.nets,
                       "box_candidates": stats.box_candidates,
                       "exact_tests": stats.exact_tests,
                       "touching_pairs": stats.touching_pairs,
                       "indexed_rings": stats.indexed_rings,
                       "index_entries": stats.index_entries,
                       "peak_prepared_bytes": stats.peak_prepared_bytes,
                       "device_joins": stats.device_joins,
                       "device_stack_seconds": stats.device_stack_seconds,
                       "device_join_seconds": stats.device_join_seconds,
                       "host_join_seconds": stats.host_join_seconds,
                       "prepare_seconds": stats.prepare_seconds,
                       "join_seconds": stats.join_seconds,
                       "unite_seconds": stats.unite_seconds}


#: Why :func:`component_totals` declined, by the C++ side's code.
_TOTALS_REFUSALS = {1: "sloped edge", 2: "negative winding", 3: "sweeps disagree",
                    4: "ring crosses itself"}


def component_totals(x, y, sizes, comp, int n_comp, bint perimeter, int threads=0,
                     uint64_t band_vertices=0, uint64_t batch_vertices=0, take=None):
    """Per-component union area and boundary length of Manhattan rings, in C++.

    Parameters
    ----------
    x, y, sizes : array
        The rings' stream (any winding; each ring is made positive, as the
        merge makes it). Read as int64.
    comp : array
        int64 component per ring, each in ``[0, n_comp)``.
    n_comp : int
        Component count (the length of the answer).
    perimeter : bool
        Whether the boundary length is wanted (else it comes back zero and
        only the area sweep runs).
    threads : int, optional
        The OpenMP team; 0 is the runtime's current setting.
    band_vertices : int, optional
        A component of more vertices is swept in bands across its sweep
        (up to one per thread); 0 is the default, 2**18. A test lowers it.
    batch_vertices : int, optional
        The components are swept in batches of whole components, in
        component order, each of at most this many vertices (a larger
        component alone), one batch's tasks held at a time; 0 is one batch.
        The answer does not depend on it.
    take : array, optional
        One flag a ring (uint8): only the flagged rings are swept, the others
        are not there -- 1.2.0's split sweeps its Manhattan copies and its
        near copies over the same stream. None takes every ring.

    Returns
    -------
    tuple or str
        ``(area, boundary)``, int64 per component: the area in square dbu
        and the boundary length in dbu of the union of each component's
        rings -- what merging each component and measuring its polygons
        answers -- or, when the C++ side declines, the reason (a ring with
        a sloped edge, a ring crossing itself, or a point winding below
        zero); the caller then merges instead.

    Notes
    -----
    Two sweeps per component (``src/kernel/connectivity/
    component_totals.hpp``), the components in parallel; no polygon is
    built. Memory while a component is swept: 24 B per edge, 8 B per
    distinct coordinate and 42 B per elementary interval of its rings.
    INT32 COORDINATES ARE READ IN PLACE: widened to int64 here they were a
    whole layer's copy at 16 B a vertex (0.9 GB for GF180 caravel's 13.7 M
    contacts), whatever the batches.
    """
    xs, ys, ss = _stream(x, y, sizes, keep_width=True)
    cs = np.ascontiguousarray(_integers("comp", comp, 1), dtype=np.int64)
    if cs.shape[0] != ss.shape[0]:
        raise ValueError(f"component_totals: {cs.shape[0]} components for "
                         f"{ss.shape[0]} rings")
    if n_comp < 0:
        raise ValueError("component_totals: a negative component count")
    if cs.size and (int(cs.min()) < 0 or int(cs.max()) >= n_comp):
        raise ValueError("component_totals: a component out of range")
    area = np.zeros(max(n_comp, 1), dtype=np.int64)
    boundary = np.zeros(max(n_comp, 1), dtype=np.int64)
    cdef CComponentRings rings
    cdef int64_t[::1] vx
    cdef int64_t[::1] vy
    cdef int32_t[::1] wx
    cdef int32_t[::1] wy
    cdef int64_t[::1] vs = ss
    cdef int64_t[::1] vc = cs
    cdef int64_t[::1] va = area
    cdef int64_t[::1] vb = boundary
    cdef int64_t dummy = 0
    if xs.dtype == np.int32:
        wx, wy = xs, ys
        rings.x = &dummy
        rings.y = &dummy
        rings.x32 = &wx[0] if wx.shape[0] else NULL
        rings.y32 = &wy[0] if wy.shape[0] else NULL
    else:
        vx, vy = xs, ys
        rings.x = &vx[0] if vx.shape[0] else &dummy
        rings.y = &vy[0] if vy.shape[0] else &dummy
        rings.x32 = NULL
        rings.y32 = NULL
    rings.sizes = &vs[0] if vs.shape[0] else &dummy
    rings.comp = &vc[0] if vc.shape[0] else &dummy
    rings.rings = <size_t>vs.shape[0]
    rings.vertices = <uint64_t>xs.shape[0]
    rings.components = <size_t>n_comp
    rings.band_vertices = band_vertices
    rings.batch_vertices = batch_vertices
    cdef uint8_t[::1] vt
    rings.take = NULL
    if take is not None:
        vt = np.ascontiguousarray(take, dtype=np.uint8)
        if vt.shape[0] != ss.shape[0]:
            raise ValueError(f"component_totals: {vt.shape[0]} take flags for {ss.shape[0]} rings")
        if vt.shape[0]:
            rings.take = &vt[0]
    cdef int32_t code
    with nogil:
        code = c_component_totals(rings, perimeter, threads, &va[0], &vb[0])
    if code != 0:
        return _TOTALS_REFUSALS.get(code, f"refused ({code})")
    return area[:n_comp], boundary[:n_comp]


def component_ring_split(x, y, sizes, comp, take=None, int threads=0):
    """1.2.0's split of a layer's copies for the totals, in C++.

    Parameters
    ----------
    x, y, sizes : array
        The rings' stream (int32 columns are read in place).
    comp : array
        int64 component per ring.
    take : array, optional
        uint8 per ring: only these rings are classed (the others answer 0).

    Returns
    -------
    tuple of numpy.ndarray
        ``(sloped, near)``, uint8 per ring: a sloped edge (the closing one
        included); not sloped and its box grown by one dbu meeting a sloped
        ring's box of the same component (``connectivity/
        component_totals.hpp``, ``component_ring_split``).
    """
    xs, ys, ss = _stream(x, y, sizes, keep_width=True)
    cs = np.ascontiguousarray(_integers("comp", comp, 1), dtype=np.int64)
    if cs.shape[0] != ss.shape[0]:
        raise ValueError(f"component_ring_split: {cs.shape[0]} components for {ss.shape[0]} rings")
    sloped = np.zeros(max(ss.shape[0], 1), dtype=np.uint8)
    near = np.zeros(max(ss.shape[0], 1), dtype=np.uint8)
    cdef CComponentRings rings
    cdef int64_t[::1] vx
    cdef int64_t[::1] vy
    cdef int32_t[::1] wx
    cdef int32_t[::1] wy
    cdef int64_t[::1] vs = ss
    cdef int64_t[::1] vc = cs
    cdef uint8_t[::1] vsl = sloped
    cdef uint8_t[::1] vne = near
    cdef uint8_t[::1] vt
    cdef int64_t dummy = 0
    if xs.dtype == np.int32:
        wx, wy = xs, ys
        rings.x = &dummy
        rings.y = &dummy
        rings.x32 = &wx[0] if wx.shape[0] else NULL
        rings.y32 = &wy[0] if wy.shape[0] else NULL
    else:
        vx, vy = xs, ys
        rings.x = &vx[0] if vx.shape[0] else &dummy
        rings.y = &vy[0] if vy.shape[0] else &dummy
        rings.x32 = NULL
        rings.y32 = NULL
    rings.sizes = &vs[0] if vs.shape[0] else &dummy
    rings.comp = &vc[0] if vc.shape[0] else &dummy
    rings.rings = <size_t>vs.shape[0]
    rings.vertices = <uint64_t>xs.shape[0]
    rings.components = 0
    rings.band_vertices = 0
    rings.batch_vertices = 0
    rings.take = NULL
    if take is not None:
        vt = np.ascontiguousarray(take, dtype=np.uint8)
        if vt.shape[0] != ss.shape[0]:
            raise ValueError(f"component_ring_split: {vt.shape[0]} take flags for {ss.shape[0]} rings")
        if vt.shape[0]:
            rings.take = &vt[0]
    if ss.shape[0]:
        with nogil:
            c_component_ring_split(rings, threads, &vsl[0], &vne[0])
    return sloped[:ss.shape[0]], near[:ss.shape[0]]


def component_merged_totals(x, y, sizes, comp, int n_comp, bint perimeter, take=None,
                            uint64_t batch_vertices=0, int threads=0):
    """Per-component merged area and boundary length of the flagged rings, in C++.

    Parameters
    ----------
    x, y, sizes : array
        The rings' stream (int32 columns are read in place).
    comp : array
        int64 component per ring, each in ``[0, n_comp)``.
    n_comp : int
        Component count (the length of the answer).
    perimeter : bool
        Whether the boundary length is wanted (else zeros).
    take : array, optional
        uint8 per ring: only these rings are merged (1.2.0's split hands
        ``B u S``); None takes every ring.
    batch_vertices : int, optional
        Batches of whole components of at most this many vertices, one
        batch at a time (1.2.0's ``_merged_component_batches``); 0 is one.

    Returns
    -------
    tuple of numpy.ndarray
        int64 area (dbu^2) and boundary length (dbu) per component: each
        component's merge measured as ``port_p5_net_geometry`` measures a
        net (``connectivity/component_totals.hpp``, ``merged_totals``).
    """
    xs, ys, ss = _stream(x, y, sizes, keep_width=True)
    cs = np.ascontiguousarray(_integers("comp", comp, 1), dtype=np.int64)
    if cs.shape[0] != ss.shape[0]:
        raise ValueError(f"component_merged_totals: {cs.shape[0]} components for {ss.shape[0]} rings")
    if n_comp < 0:
        raise ValueError("component_merged_totals: a negative component count")
    if cs.size and (int(cs.min()) < 0 or int(cs.max()) >= n_comp):
        raise ValueError("component_merged_totals: a component out of range")
    area = np.zeros(max(n_comp, 1), dtype=np.int64)
    boundary = np.zeros(max(n_comp, 1), dtype=np.int64)
    cdef CComponentRings rings
    cdef int64_t[::1] vx
    cdef int64_t[::1] vy
    cdef int32_t[::1] wx
    cdef int32_t[::1] wy
    cdef int64_t[::1] vs = ss
    cdef int64_t[::1] vc = cs
    cdef int64_t[::1] va = area
    cdef int64_t[::1] vb = boundary
    cdef uint8_t[::1] vt
    cdef int64_t dummy = 0
    if xs.dtype == np.int32:
        wx, wy = xs, ys
        rings.x = &dummy
        rings.y = &dummy
        rings.x32 = &wx[0] if wx.shape[0] else NULL
        rings.y32 = &wy[0] if wy.shape[0] else NULL
    else:
        vx, vy = xs, ys
        rings.x = &vx[0] if vx.shape[0] else &dummy
        rings.y = &vy[0] if vy.shape[0] else &dummy
        rings.x32 = NULL
        rings.y32 = NULL
    rings.sizes = &vs[0] if vs.shape[0] else &dummy
    rings.comp = &vc[0] if vc.shape[0] else &dummy
    rings.rings = <size_t>vs.shape[0]
    rings.vertices = <uint64_t>xs.shape[0]
    rings.components = <size_t>n_comp
    rings.band_vertices = 0
    rings.batch_vertices = batch_vertices
    rings.take = NULL
    if take is not None:
        vt = np.ascontiguousarray(take, dtype=np.uint8)
        if vt.shape[0] != ss.shape[0]:
            raise ValueError(f"component_merged_totals: {vt.shape[0]} take flags for {ss.shape[0]} rings")
        if vt.shape[0]:
            rings.take = &vt[0]
    with nogil:
        c_merged_totals(rings, perimeter, threads, &va[0], &vb[0])
    return area[:n_comp], boundary[:n_comp]


def merged_totals_batches(reset=False):
    """The split's merged share's batches; FOR TESTS ONLY.

    Returns
    -------
    tuple of int
        ``(batches, most vertices in one batch)`` since the last reset.
    """
    cdef pair[uint64_t, uint64_t] counts = c_merged_totals_batches(bool(reset))
    return counts.first, counts.second


def merged_totals_strips(reset=False):
    """The merged share's strip-wise components; FOR TESTS ONLY.

    Returns
    -------
    tuple of int
        ``(components totalled by strips, strips merged, most vertices one
        strip held)`` since the last reset: a Manhattan component above the
        batch is totalled strip by strip (``component_merged_totals``).
    """
    cdef uint64_t out[3]
    c_merged_totals_strips(bool(reset), out)
    return out[0], out[1], out[2]


def component_totals_batches(reset=False):
    """The component sweep's batches; FOR TESTS ONLY.

    Returns
    -------
    tuple of int
        ``(batches, most vertices in one batch)`` since the last reset;
        ``reset`` zeroes both after reading them.
    """
    cdef pair[uint64_t, uint64_t] counts = c_component_totals_batches(bool(reset))
    return counts.first, counts.second


def _integers(name, column, ndim):
    """One column as an integer array of ``ndim`` dimensions, or refuse.

    Raises
    ------
    TypeError
        For a column that is not integers (an empty one may be any type).
    ValueError
        For a column of another dimension.
    """
    arr = np.asarray(column)
    if arr.ndim != ndim:
        raise ValueError(f"ring stream: {name} must be {ndim}-D, "
                         f"not {arr.ndim}-D")
    if arr.size and arr.dtype.kind not in "iu":
        raise TypeError(f"ring stream: {name} must hold integers, "
                        f"not {arr.dtype}")
    return arr


#: The largest |coordinate| the geometry core's geometry takes (``_stream``).
_COORDINATE_LIMIT = 1 << 60


def _stream(x, y, sizes, keep_width=False):
    """Three contiguous int64 columns of a CHECKED ring stream.

    With ``keep_width``, int32 coordinates come back as contiguous int32
    columns, not widened (a caller whose C++ side reads them in place);
    any other width is int64 as without it.

    Raises
    ------
    TypeError
        For a column that is not integers, or x and y of two widths.
    ValueError
        For a column that is not one-dimensional, x and y of two
        lengths, a coordinate beyond +-2**60, a negative size, or sizes
        that do not add up to the vertex count.

    Notes
    -----
    THE C++ SIDE TRUSTS THE STREAM: it walks ``sizes`` and reads that
    many vertices from ``x`` and ``y``. A stream whose sizes overrun the
    columns was read out of bounds -- a segmentation fault for
    ``sizes = [4, 50000000]`` over four vertices, a garbage coordinate for
    a ``y`` one short. Every stream is checked here, before that walk.

    THE COORDINATES ARE BOUNDED TOO, at +-2**60 (the C++ side holds the
    same bound): the geometry core's geometry takes spans, cell offsets and
    cross products in int64, which a coordinate past that range
    overflows. An int32 layout is 2**29 times inside it.
    """
    xs = _integers("x", x, 1)
    ys = _integers("y", y, 1)
    ss = _integers("sizes", sizes, 1)
    if xs.size and ys.size and xs.dtype != ys.dtype:
        raise TypeError(f"ring stream: x and y share one width, "
                        f"not {xs.dtype} and {ys.dtype}")
    if xs.shape[0] != ys.shape[0]:
        raise ValueError(f"ring stream: x and y have {xs.shape[0]} and "
                         f"{ys.shape[0]} vertices")
    for name, column in (("x", xs), ("y", ys)):  # loop-ok: two columns
        if column.size and (int(column.min()) < -_COORDINATE_LIMIT
                            or int(column.max()) > _COORDINATE_LIMIT):
            raise ValueError(f"ring stream: a {name} coordinate beyond "
                             f"+-2**60, the geometry core's range")
    ss = np.ascontiguousarray(ss, dtype=np.int64)
    n = xs.shape[0]
    if ss.size and int(ss.min()) < 0:
        raise ValueError("ring stream: a ring size is negative")
    # THE SUM CANNOT WRAP: sizes ``[2**62] * 4 + [4]`` over four vertices
    # summed to 4 in int64 and passed. Every size is at most the vertex
    # count first; the int64 sum is then exact while ``len(sizes) * n``
    # stays below 2**63, and is taken in Python integers past that.
    if ss.size and int(ss.max()) > n:
        raise ValueError(f"ring stream: a ring of {int(ss.max())} "
                         f"vertices, the columns hold {n}")
    total = int(ss.sum()) if ss.size * n < (1 << 63) \
        else int(np.sum(ss, dtype=object))
    if total != n:
        raise ValueError(f"ring stream: sizes add up to {total} "
                         f"vertices, the columns hold {n}")
    width = np.int32 if keep_width and xs.dtype == np.int32 and ys.dtype == np.int32 else np.int64
    return (np.ascontiguousarray(xs, dtype=width),
            np.ascontiguousarray(ys, dtype=width), ss)


def check_stream(x, y, sizes):
    """A ring stream as three contiguous int64 columns, once checked.

    Parameters
    ----------
    x, y, sizes : array
        The ragged stream.

    Returns
    -------
    tuple of numpy.ndarray
        ``(x, y, sizes)``, int64.

    Raises
    ------
    TypeError, ValueError
        For a stream the C++ side could not walk safely (see ``_stream``).
    """
    return _stream(x, y, sizes)


def unique_box_rows(rows):
    """The distinct rows of an ``(n, 4)`` int64 table, sorted, in C++.

    Parameters
    ----------
    rows : numpy.ndarray
        ``(n, 4)`` integer rows (read as int64; copied once when not
        C-contiguous int64).

    Returns
    -------
    numpy.ndarray
        ``(k, 4)`` int64: each distinct row once, in ascending lexicographic
        order of the signed columns -- ``numpy.unique(rows, axis=0)``,
        value for value.

    Raises
    ------
    ValueError
        If ``rows`` is not two-dimensional with four columns.

    Notes
    -----
    numpy sorts such a table as a structured type, one generic comparison
    call per compare; this sorts 32-byte keys (``bridge/row_unique.hpp``).
    Cost: O(n log n), the interpreter lock released; memory, one copy of
    the rows while sorting plus the answer.
    """
    table = np.ascontiguousarray(rows, dtype=np.int64)
    if table.ndim != 2 or table.shape[1] != 4:
        raise ValueError(f"unique_box_rows: rows of shape {table.shape}, not (n, 4)")
    cdef size_t n = table.shape[0]
    out = np.empty((n, 4), dtype=np.int64)
    if n == 0:
        return out
    cdef int64_t[:, ::1] src = table
    cdef int64_t[:, ::1] dst = out
    cdef size_t kept
    with nogil:
        kept = c_unique_sorted_rows4(&src[0, 0], n, &dst[0, 0])
    return out[:kept].copy() if kept < n else out


cdef void _fill64(vector[int64_t]& out, values) except *:
    """``out`` = the values of a one-dimensional int64 array-like, copied once."""
    cdef int64_t[::1] view = np.ascontiguousarray(values, dtype=np.int64)
    cdef size_t n = view.shape[0]
    out.resize(n)
    cdef size_t i
    for i in range(n):
        out[i] = view[i]


cdef object _take64(vector[int64_t]& v):
    """One C++ int64 vector copied into a numpy array, the vector freed at once."""
    arr = _copy64(v)
    v.clear()
    v.shrink_to_fit()
    return arr


cdef object _take_coords(vector[int64_t]& v, bint narrow):
    """One C++ coordinate vector as numpy -- int32 when ``narrow`` and every value fits, else int64 -- freed at once.

    Returns None (the vector freed too) when ``narrow`` and a value leaves int32.
    """
    cdef size_t i, n = v.size()
    cdef int32_t[::1] v32
    if not narrow:
        return _take64(v)
    for i in range(n):
        if v[i] < -2147483648 or v[i] > 2147483647:
            v.clear()
            v.shrink_to_fit()
            return None
    arr = np.empty(n, dtype=np.int32)
    v32 = arr
    for i in range(n):
        v32[i] = <int32_t>v[i]
    v.clear()
    v.shrink_to_fit()
    return arr


cdef object _copy64(vector[int64_t]& v):
    """One C++ int64 vector, copied into a numpy array."""
    arr = np.empty(v.size(), dtype=np.int64)
    cdef int64_t[::1] view = arr
    cdef size_t i
    for i in range(v.size()):
        view[i] = v[i]
    return arr


def pair_polygons(first, second, int64_t e):
    """Every edge pair's polygon, enlarged by ``e``; the degenerate ones dropped.

    Parameters
    ----------
    first, second : tuple of array
        The pairs' two edges, four integer columns each: ``(x1, y1, x2, y2)``.
    e : int
        The enlargement in dbu, of either sign.

    Returns
    -------
    tuple or None
        ``(x, y, sizes, keep)``: int64 vertex stream of the surviving rings
        (first vertex not repeated), int64 vertices per ring (three or
        four), and one bool per pair. None when ``|e|`` is past ``2**30``, a
        coordinate leaves ``+-2**29`` or a hull walk does not settle; the
        caller then refuses the call (the command's interface, or an
        OverflowError).

    Notes
    -----
    ``bridge::pair_polygons``: per pair, the same integers release
    1.2.0's Python kernel (``compute.pairconv.pair_polygons``) formed.
    Memory: the eight columns widened to int64 when they are not, and the
    answer.
    """
    cols = [np.ascontiguousarray(c, dtype=np.int64)  # loop-ok: eight columns
            for c in (*first, *second)]
    cdef size_t count = cols[0].shape[0]
    for c in cols:  # loop-ok: eight columns
        if c.ndim != 1 or <size_t>c.shape[0] != count:
            raise ValueError("pair_polygons: eight one-dimensional columns "
                             "of one length")
    cdef int64_t dummy = 0
    cdef const int64_t* ptrs[8]
    cdef int64_t[::1] view
    cdef int k
    for k in range(8):
        view = cols[k]
        ptrs[k] = &view[0] if count else &dummy
    cdef vector[int64_t] x
    cdef vector[int64_t] y
    cdef vector[int64_t] sizes
    cdef vector[uint8_t] keep
    cdef cppbool ok
    with nogil:
        ok = c_pair_polygons(ptrs, count, e, x, y, sizes, keep)
    if not ok:
        return None
    kept = np.empty(count, dtype=np.uint8)
    cdef uint8_t[::1] kv = kept
    if count:
        memcpy(&kv[0], keep.data(), count)
    return _copy64(x), _copy64(y), _copy64(sizes), kept.view(bool)


cdef object _owned_columns(void* block, int64_t rows, bint wide):
    """Eight C++ columns as one ``(8, rows)`` numpy array that OWNS them.

    Parameters
    ----------
    block : void*
        ``rows * 8`` int32 (or int64 with ``wide``) values from malloc,
        column-major; null when ``rows`` is 0.
    rows : int
        Values per column.
    wide : bool
        int64 columns, else int32.

    Returns
    -------
    numpy.ndarray
        The block itself, no copy: a Cython array frees it with ``free``
        when the last view of it goes, and every column the product makes
        of it (``out[c]``) is such a view.
    """
    cdef view.array owner
    if rows == 0 or block == NULL:
        return np.zeros((8, 0), dtype=np.int64 if wide else np.int32)
    if wide:
        owner = <int64_t[:8 * rows]> <int64_t*> block
    else:
        owner = <int32_t[:8 * rows]> <int32_t*> block
    owner.callback_free_data = free
    return np.asarray(owner).reshape(8, rows)


def sized_per_frame(uint32_t layer_key, x, y, sizes, frame, int64_t dx,
                    int64_t dy, int32_t mode):
    """A ring stream sized frame by frame: the deep route's ``sized``.

    Parameters
    ----------
    layer_key : int
        ``layer << 16 | datatype``.
    x, y : numpy.ndarray
        The vertices, int32 or int64 (one width for both): read in place.
    sizes : numpy.ndarray
        int64 vertices per ring, in the product's convention; they must
        add up to ``len(x)`` (checked in C++ before any ring is read).
    frame : numpy.ndarray
        int64 per ring: the cell whose coordinates the ring is in.
    dx, dy : int
        The offsets in whole dbu, as :meth:`Region.sized` takes them.
    mode : int
        The corner mode code, as :meth:`Region.sized` takes it.

    Returns
    -------
    tuple
        ``((x, y, sizes), out_frame, 0)``: the answer as a product ring
        stream (int64; one clockwise ring per polygon, its holes keyholed
        in) and the int64 frame of each ring, frames ascending -- or
        ``(None, None, refusal)`` with :meth:`Region.sized`'s refusal codes,
        for the caller to fall back on.

    Raises
    ------
    TypeError
        For columns that are not int32 / int64, or of two widths.
    ValueError
        For columns of two lengths, a frame column that is not one per
        ring, sizes that do not tile the columns, or an unknown mode.

    Notes
    -----
    EACH FRAME IS MERGED AND SIZED ON ITS OWN (``bridge::
    sized_rings_per_frame``), so whatever must meet in one answer has to
    be in one frame already: the caller lifts rings that meet, or whose
    boxes a growth would bring together, into a common frame first (the
    halo grouping). Rows of different frames are not fused with each
    other: a miter reaching beyond the offset may make two overlap.

    On an int32 run the hand-over holds, at its peak, the int64 C++
    answers and these int64 columns (up to 32 bytes per answer vertex
    while copying), and then these columns beside the caller's int32
    copy (24 bytes per vertex), for an answer that needs 8.
    """
    xs = _integers("x", x, 1)
    ys = _integers("y", y, 1)
    ss = np.ascontiguousarray(_integers("sizes", sizes, 1), dtype=np.int64)
    fs = np.ascontiguousarray(_integers("frame", frame, 1), dtype=np.int64)
    if xs.shape[0] != ys.shape[0]:
        raise ValueError(f"ring stream: x and y have {xs.shape[0]} and "
                         f"{ys.shape[0]} vertices")
    if fs.shape[0] != ss.shape[0]:
        raise ValueError(f"ring stream: {fs.shape[0]} frames for "
                         f"{ss.shape[0]} rings")
    if xs.size and xs.dtype != ys.dtype:
        raise TypeError(f"ring stream: x and y share one width, "
                        f"not {xs.dtype} and {ys.dtype}")
    xs = np.ascontiguousarray(
        xs, dtype=xs.dtype if xs.dtype in (np.int32, np.int64) else np.int64)
    ys = np.ascontiguousarray(ys, dtype=xs.dtype)
    cdef vector[CRingStream] answers
    cdef vector[int64_t] frames
    cdef int32_t refusal
    cdef uint64_t fallbacks_before = c_strip_merge_fallbacks()
    cdef uint64_t fallen_rings_before = c_strip_merge_fallback_rings()
    if xs.dtype == np.int32:
        refusal = _sized_per_frame32(layer_key, xs, ys, ss, fs, dx, dy,
                                     mode, answers, frames)
    else:
        refusal = _sized_per_frame64(layer_key, xs, ys, ss, fs, dx, dy,
                                     mode, answers, frames)
    _warn_if_strips_fell_back(fallbacks_before, fallen_rings_before,
                              <size_t>ss.shape[0])
    if refusal != 0:
        return None, None, refusal
    return _gather_frames(answers, frames)


cdef object _gather_frames(vector[CRingStream]& answers,
                           vector[int64_t]& frames):
    """The per-frame answers as ``((x, y, sizes), ring_frame, 0)``, int64.

    Each frame's answer is copied into the columns and freed before the
    next, so the C++ answers and the columns together never exceed twice
    the int64 answer.
    """
    cdef size_t f, i, n_vertices = 0, n_rings = 0
    for f in range(answers.size()):
        n_vertices += answers[f].x.size()
        n_rings += answers[f].sizes.size()
    x = np.empty(n_vertices, dtype=np.int64)
    y = np.empty(n_vertices, dtype=np.int64)
    sizes = np.empty(n_rings, dtype=np.int64)
    ring_frame = np.empty(n_rings, dtype=np.int64)
    cdef int64_t[::1] vx = x
    cdef int64_t[::1] vy = y
    cdef int64_t[::1] vs = sizes
    cdef int64_t[::1] vf = ring_frame
    cdef size_t at_vertex = 0, at_ring = 0
    for f in range(answers.size()):
        for i in range(answers[f].x.size()):
            vx[at_vertex + i] = answers[f].x[i]
            vy[at_vertex + i] = answers[f].y[i]
        for i in range(answers[f].sizes.size()):
            vs[at_ring + i] = answers[f].sizes[i]
            vf[at_ring + i] = frames[f]
        at_vertex += answers[f].x.size()
        at_ring += answers[f].sizes.size()
        answers[f].x.clear()
        answers[f].x.shrink_to_fit()
        answers[f].y.clear()
        answers[f].y.shrink_to_fit()
        answers[f].sizes.clear()
        answers[f].sizes.shrink_to_fit()
    return (x, y, sizes), ring_frame, 0


cdef int32_t _sized_per_frame32(uint32_t layer_key, const int32_t[::1] x,
                                const int32_t[::1] y, const int64_t[::1] sizes,
                                const int64_t[::1] frame, int64_t dx,
                                int64_t dy, int32_t mode,
                                vector[CRingStream]& answers,
                                vector[int64_t]& frames) except? -1:
    # sized_per_frame() at int32: pointers to the caller's own buffers.
    cdef int32_t dummy = 0
    cdef int64_t none = 0
    cdef const int32_t* px = &x[0] if x.shape[0] else &dummy
    cdef const int32_t* py = &y[0] if y.shape[0] else &dummy
    cdef const int64_t* ps = &sizes[0] if sizes.shape[0] else &none
    cdef const int64_t* pf = &frame[0] if frame.shape[0] else &none
    return sized_rings_per_frame(layer_key, px, py, ps,
                                 <size_t>sizes.shape[0], <uint64_t>x.shape[0],
                                 pf, dx, dy, mode, answers, frames)


cdef int32_t _sized_per_frame64(uint32_t layer_key, const int64_t[::1] x,
                                const int64_t[::1] y, const int64_t[::1] sizes,
                                const int64_t[::1] frame, int64_t dx,
                                int64_t dy, int32_t mode,
                                vector[CRingStream]& answers,
                                vector[int64_t]& frames) except? -1:
    # sized_per_frame() at int64: as _sized_per_frame32.
    cdef int64_t dummy = 0
    cdef int64_t none = 0
    cdef const int64_t* px = &x[0] if x.shape[0] else &dummy
    cdef const int64_t* py = &y[0] if y.shape[0] else &dummy
    cdef const int64_t* ps = &sizes[0] if sizes.shape[0] else &none
    cdef const int64_t* pf = &frame[0] if frame.shape[0] else &none
    return sized_rings_per_frame(layer_key, px, py, ps,
                                 <size_t>sizes.shape[0], <uint64_t>x.shape[0],
                                 pf, dx, dy, mode, answers, frames)


#: The kernels' codes per product word (src/kernel/checks/pair_rules.hpp and
#: distance_checks.hpp).
_FACING = {"material": 0, "empty": 1}
_POOLS = {"two_layer": 0, "self": 1, "intra": 2}
_METRICS = {"euclidian": 0, "square": 1, "projection": 2}
_ZERO_DISTANCE = {"never": 0, "overlapping": 1, "collinear_touching": 2,
                  "touching": 3, "always": 4}
#: The net constraint of a distance check, as ``checks::NetMatch`` codes.
_NET_MATCH = {"any": 0, "same": 1, "different": 2}

#: ``Region.clip_edges``' piece choices, as ``bridge::EdgeClipKeep`` codes.
_CLIP_KEEP = {"inside_part": 0, "outside_part": 1, "and": 2, "not": 3}

#: ``Edges.boolean``'s operators, as ``bridge::EdgeBooleanKeep`` codes.
_EDGE_BOOLEAN_KEEP = {"and": 0, "not": 1}

#: ``Region.extent_rows``' measures, as ``bridge::BoxExtent`` codes.
_BOX_EXTENT = {"width": 0, "height": 1, "min": 2, "max": 3}


cdef class Edges:
    """One flat-engine ``EdgeSet``.

    Notes
    -----
    Built only by a :class:`Region` operation or :meth:`from_rows`.
    """

    cdef unique_ptr[CEdgeSet] _impl
    cdef readonly uint32_t layer_key

    @staticmethod
    cdef Edges wrap(unique_ptr[CEdgeSet] ptr, uint32_t layer_key):
        cdef Edges out = Edges.__new__(Edges)
        out._impl = move(ptr)
        out.layer_key = layer_key
        return out

    @staticmethod
    def from_rows(uint32_t layer_key, rows):
        """An edge set over product edge rows.

        Parameters
        ----------
        layer_key : int
            ``layer << 16 | datatype``.
        rows : array
            ``(n, 4)`` x1, y1, x2, y2 in the product's (clockwise)
            direction.

        Returns
        -------
        Edges
            The set, every edge reversed to the geometry core's direction.

        Raises
        ------
        TypeError, ValueError
            For rows that are not ``(n, 4)`` integers.
        OverflowError
            For a coordinate past int32.
        """
        arr = _integers("edge rows", rows, 2)
        if arr.size and arr.shape[1] != 4:
            raise ValueError(f"edge rows: 4 columns per edge, not "
                             f"{arr.shape[1]}")
        cdef int64_t[:, ::1] view = np.ascontiguousarray(
            arr.reshape(-1, 4), dtype=np.int64)
        cdef size_t n = view.shape[0]
        cdef int64_t dummy = 0
        cdef const int64_t* data = &view[0, 0] if n else &dummy
        return Edges.wrap(edge_set_from_rows(layer_key, data, n, True),
                          layer_key)

    def count(self):
        """How many edges.

        Returns
        -------
        int
            The edge count.
        """
        return self._impl.get().size()

    def rows(self):
        """The edges, in the product's direction.

        Returns
        -------
        numpy.ndarray
            ``(n, 4)`` int32 x1, y1, x2, y2.
        """
        cdef vector[int32_t] out
        edges_from_edge_set(self._impl.get()[0], True, out)
        arr = np.empty(out.size(), dtype=np.int32)
        cdef int32_t[::1] view = arr
        cdef size_t i
        for i in range(out.size()):
            view[i] = out[i]
        return arr.reshape(-1, 4)

    def with_angle(self, double lo, double hi, bint absolute, bint exact,
                   bint negate):
        """Edges by orientation.

        Parameters
        ----------
        lo, hi : float
            Degrees: the window ``[lo, hi)``, or with ``exact`` the one
            angle ``lo``.
        absolute : bool
            Compare the angle's magnitude.
        exact : bool
            The exact form.
        negate : bool
            Keep the edges the selector rejects.

        Returns
        -------
        Edges
            The selection.
        """
        cdef CEdgeSet* me = self._impl.get()
        if exact:
            if negate:
                return Edges.wrap(me.without_angle_value(lo, absolute),
                                  self.layer_key)
            return Edges.wrap(me.with_angle_value(lo, absolute),
                              self.layer_key)
        if negate:
            return Edges.wrap(me.without_angle_range(lo, hi, absolute),
                              self.layer_key)
        return Edges.wrap(me.with_angle_range(lo, hi, absolute),
                          self.layer_key)

    def rows_of(self, Edges subset):
        """Where the edges of a selection of this set sit in it.

        Parameters
        ----------
        subset : Edges
            An in-order selection of this set's edges.

        Returns
        -------
        numpy.ndarray
            int64, one position per edge of ``subset``, in its order; -1
            from the first edge not found walking forward.
        """
        cdef vector[int64_t] rows = subset_edge_rows(self._impl.get()[0],
                                                     subset._impl.get()[0])
        return _copy64(rows)

    def length_rows(self, lo, hi, bint hi_inclusive, bint negate,
                    bint points_live=False):
        """The positions of the edges a length window keeps (or rejects).

        Parameters
        ----------
        lo, hi : int or None
            The window's bounds in dbu, each at least 0 and inside int64;
            None drops the term.
        hi_inclusive : bool
            The exact form: ``length <= hi`` instead of ``length < hi``.
        negate : bool
            ``without_length``: the edges outside the window.
        points_live : bool, optional
            Measure a zero-length edge at length 0 instead of dropping it:
            the reading of a MERGED set, whose points are lone points no
            merged edge holds.

        Returns
        -------
        numpy.ndarray or None
            int64 positions in this set, ascending; None when a
            coordinate of the set lies outside the product's +-2**29
            window, so the caller answers otherwise
            (``bridge/edge_length.hpp``).

        Notes
        -----
        The edges' rounded lengths, a zero-length edge kept by neither
        form unless ``points_live``. The edge cache is read in 1 MiB blocks: 8 B per kept edge,
        nothing per edge read.
        """
        cdef CLengthWindow window
        cdef vector[int64_t] rows
        cdef cppbool answered
        window.has_lo = lo is not None
        window.lo = 0 if lo is None else lo
        window.has_hi = hi is not None
        window.hi = 0 if hi is None else hi
        window.hi_inclusive = hi_inclusive
        window.negate = negate
        window.points_live = points_live
        with nogil:
            answered = edge_rows_by_length(self._impl.get()[0], window, rows)
        if not answered:
            return None
        return _copy64(rows)

    def join(self, Edges other):
        """Both edge sets, concatenated.

        Returns
        -------
        Edges
            The concatenation.
        """
        return Edges.wrap(self._impl.get().join(other._impl.get()[0]),
                          self.layer_key)

    def self_pairs(self, str faces, int64_t d, bint inclusive, str metric,
                   double angle_limit, str zero_distance,
                   int64_t min_projection, int64_t max_projection,
                   bint whole_edges, bint wide):
        """A single-layer positive check of these edges, as marker columns.

        Parameters
        ----------
        faces : {"material", "empty"}
            Across which side both edges of a pair face each other: width
            is material, space empty.
        d : int
            The rule value in dbu, at least 0.
        inclusive : bool
            ``<=`` rather than ``<``: the value plus one dbu.
        metric, angle_limit, zero_distance, min_projection, max_projection, whole_edges, wide
            As :meth:`Region.distance_pairs`.

        Returns
        -------
        numpy.ndarray
            ``(8, rows)``, as :meth:`Region.distance_pairs` answers.

        Raises
        ------
        KeyError
            For a word that is not one of the above.
        ValueError
            For a distance or an angle limit the kernels refuse.

        Notes
        -----
        EVERY EDGE IS A BODY OF ITS OWN, and nothing shields: an edge
        collection has no polygons (``bridge::edge_set_distance_pairs``).
        """
        cdef CCheckOptions options
        cdef CPairColumns columns
        cdef CCompareOp op = <CCompareOp>(1 if inclusive else 0)
        options.subject_faces = <CFacingSide><int>_FACING[faces]
        options.partner_faces = <CFacingSide><int>_FACING[faces]
        options.pool = _POOLS["self"]
        options.rule_dbu = <double>d
        options.one_dbu = 1.0
        options.different_polygons = False
        options.metric = <CMetric><int>_METRICS[metric]
        options.angle_limit_deg = angle_limit
        options.zero_distance = <CZeroDistance><int>_ZERO_DISTANCE[zero_distance]
        options.min_proj_dbu = min_projection
        options.max_proj_dbu = max_projection
        options.with_shielding = False
        options.whole_edges = whole_edges
        options.return_source_ids = False
        options.different_properties = False
        options.threads = 0
        options.debug = False
        options.split_big_subjects = True
        options.near_edge_pools = True
        options.team_min_candidates = 8388608
        with nogil:
            edge_set_distance_pairs(self._impl.get()[0], op, options, wide,
                                    columns)
        return _owned_columns(columns.release(), columns.rows(), wide)

    def with_angle_family(self, str family, bint negate=False):
        """Filter an angle family using the native integer predicates."""
        cdef int32_t preset = {"ortho": 1, "diagonal": 2, "diagonal_only": 3}[family]
        if negate:
            return Edges.wrap(self._impl.get().without_angle_preset(preset), self.layer_key)
        return Edges.wrap(self._impl.get().with_angle_preset(preset), self.layer_key)

    def select(self, rows):
        """The edges at the given row positions, in this set's order.

        Parameters
        ----------
        rows : array-like
            int64 positions, strictly ascending, each below ``count()``
            (the caller checks them).

        Returns
        -------
        Edges
            Those edges (``EdgeSet::select_by_mask``).
        """
        cdef size_t n = self._impl.get().size()
        cdef vector[uint8_t] keep
        keep.assign(n, 0)
        cdef int64_t[::1] view = np.ascontiguousarray(rows, dtype=np.int64)
        cdef Py_ssize_t i
        for i in range(view.shape[0]):
            keep[view[i]] = 1
        return Edges.wrap(self._impl.get().select_by_mask(keep),
                          self.layer_key)

    def merged(self, budget=None):
        """This set read with merged semantics, or None when it is merged already.

        Parameters
        ----------
        budget : int, optional
            Bytes of probes the first step ("does anything merge?") holds at
            a time; None for the default (64 MiB). 0 skips that step and
            merges a copy of every edge -- the reference the step's answer
            equals row for row.

        Returns
        -------
        Edges or None
            A new set holding the merged edges (``bridge::merged_edge_set``:
            collinear edges of one direction that touch or overlap joined,
            duplicates dropped, an edge and its reverse cancelled where they
            overlap, a zero-length edge dropped where a merged edge holds its
            point and kept once otherwise), in this set's row order where
            nothing merged; None when the merge changes no row, so the caller
            keeps this set and pays for no copy.

        Raises
        ------
        RuntimeError
            Past 2^32 - 1 edges (the C++ ``std::length_error``).
        ValueError
            For a negative budget.

        Notes
        -----
        Memory (``bridge::merged_edge_set``): the edges are read in place
        (the cache mapped, no copy) and checked line by line, one partition
        of about ``budget`` bytes of probes at a time -- nothing per edge
        when nothing merges. When some lines merge and hold at most half
        the edges, only their edges are gathered (20 B each) and merged;
        otherwise a copy of every edge (16 B) and the merge's 25 B per edge.
        The new set holds 16 B per merged edge. O(n log n).
        """
        cdef size_t check_budget = kMergeCheckBudgetBytes
        if budget is not None:
            if budget < 0:
                raise ValueError(f"merge check budget: {budget} < 0")
            check_budget = budget
        cdef unique_ptr[CEdgeSet] out
        with nogil:
            out = merged_edge_set(self._impl.get()[0], check_budget)
        if out.get() == NULL:
            return None
        return Edges.wrap(move(out), self.layer_key)

    def meeting(self, Edges other, bint keep_meeting):
        """This set's edges that share a point with ``other``'s, or share none.

        Parameters
        ----------
        other : Edges
            The argument edges, taken as they are.
        keep_meeting : bool
            True for the edges meeting some argument edge
            (``interacting``), False for the others (``not_interacting``).

        Returns
        -------
        Edges
            The kept edges, in this set's order (``bridge::edges_meeting``).

        Raises
        ------
        RuntimeError
            When the argument has more edges than one box grid indexes
            (the C++ ``std::length_error``): the caller answers otherwise.
        """
        cdef unique_ptr[CEdgeSet] out
        with nogil:
            out = edges_meeting(self._impl.get()[0], other._impl.get()[0],
                                keep_meeting)
        return Edges.wrap(move(out), self.layer_key)

    def meeting_region(self, Region other, bint keep_meeting):
        """This set's edges that share a point with a region, or share none.

        Parameters
        ----------
        other : Region
            The argument region, merged: its outline and its material
            both count.
        keep_meeting : bool
            True for the edges meeting it (``interacting``), False for
            the others (``not_interacting``).

        Returns
        -------
        Edges
            The kept edges, in this set's order
            (``bridge::edges_meeting_region``).

        Raises
        ------
        RuntimeError
            When the region has more rings, or a ring more edges, than
            one box grid indexes (the C++ ``std::length_error``): the
            caller answers otherwise.
        """
        cdef unique_ptr[CEdgeSet] out
        with nogil:
            out = edges_meeting_region(self._impl.get()[0],
                                       other._impl.get()[0], keep_meeting)
        return Edges.wrap(move(out), self.layer_key)

    def covered(self, Edges other, str relation, bint keep_related):
        """This set's edges by how they lie along ``other``'s.

        Parameters
        ----------
        other : Edges
            The argument edges, MERGED by the caller (as this set is).
        relation : {"covered", "sharing"}
            ``"covered"``: an edge lying wholly on one argument edge
            (``inside``). ``"sharing"``: an edge sharing a positive length
            with an argument edge, or crossed properly by one
            (``not_outside``).
        keep_related : bool
            True for the edges the relation holds for, False for the
            others (``not_inside``, ``outside``).

        Returns
        -------
        Edges
            The kept edges, in this set's order (``bridge::edges_by_cover``).

        Raises
        ------
        ValueError
            For a relation not named above.
        RuntimeError
            When the argument has more edges than one box grid indexes
            (the C++ ``std::length_error``): the caller answers otherwise.
        """
        cdef unique_ptr[CEdgeSet] out
        cdef int code
        # the codes of bridge::EdgeCover
        if relation == "covered":
            code = 0
        elif relation == "sharing":
            code = 1
        else:
            raise ValueError(f"unknown edge cover relation {relation!r}")
        cdef CEdgeCover which = <CEdgeCover>code
        with nogil:
            out = edges_by_cover(self._impl.get()[0], other._impl.get()[0],
                                 which, keep_related)
        return Edges.wrap(move(out), self.layer_key)

    def boolean(self, Edges other, str op):
        """``self & other`` or ``self - other`` of two edge sets.

        Parameters
        ----------
        other : Edges
            The second operand.
        op : {"and", "not"}
            Which boolean.

        Returns
        -------
        Edges
            The parts of this set's edges that lie on ``other``'s edges
            (``"and"``) or on none of them (``"not"``), each operand read
            as its own signed cover of every line, running this set's way
            (``bridge::edge_sets_boolean``).

        Raises
        ------
        ValueError
            For an ``op`` that is not one of the two.
        """
        cdef int code = _EDGE_BOOLEAN_KEEP.get(op, -1)
        if code < 0:
            raise ValueError(f"boolean: op is 'and' or 'not', not {op!r}")
        cdef CEdgeBooleanKeep keep = <CEdgeBooleanKeep>code
        cdef unique_ptr[CEdgeSet] out
        with nogil:
            out = edge_sets_boolean(self._impl.get()[0], other._impl.get()[0],
                                    keep)
        return Edges.wrap(move(out), self.layer_key)

    def two_layer_pairs(self, Edges partner, str subject_faces,
                        str partner_faces, int64_t d, bint inclusive,
                        str metric, double angle_limit, str zero_distance,
                        int64_t min_projection, int64_t max_projection,
                        bint whole_edges, bint wide):
        """A two-layer positive check of these edges against ``partner``.

        Parameters
        ----------
        partner : Edges
            The other edge collection.
        subject_faces, partner_faces : {"material", "empty"}
            Across which side this set's edge and the partner's edge face
            each other: ``enclosed`` is ``"empty"`` / ``"material"``,
            ``separation`` ``"empty"`` / ``"empty"``.
        d, inclusive, metric, angle_limit, zero_distance, min_projection, max_projection, whole_edges, wide
            As :meth:`self_pairs`.

        Returns
        -------
        numpy.ndarray
            ``(8, rows)``, this set's edge first, as
            :meth:`Region.distance_pairs` answers.

        Raises
        ------
        KeyError
            For a word that is not one of the above.
        ValueError
            For a distance or an angle limit the kernels refuse.

        Notes
        -----
        BOTH SETS ARE READ AS MERGED EDGES, and nothing shields
        (``bridge::edge_sets_two_layer_pairs``). Neither set is changed.
        """
        cdef CCheckOptions options
        cdef CPairColumns columns
        cdef CCompareOp op = <CCompareOp>(1 if inclusive else 0)
        options.subject_faces = <CFacingSide><int>_FACING[subject_faces]
        options.partner_faces = <CFacingSide><int>_FACING[partner_faces]
        options.pool = _POOLS["two_layer"]
        options.rule_dbu = <double>d
        options.one_dbu = 1.0
        options.different_polygons = True
        options.metric = <CMetric><int>_METRICS[metric]
        options.angle_limit_deg = angle_limit
        options.zero_distance = <CZeroDistance><int>_ZERO_DISTANCE[zero_distance]
        options.min_proj_dbu = min_projection
        options.max_proj_dbu = max_projection
        options.with_shielding = False
        options.whole_edges = whole_edges
        options.return_source_ids = False
        options.different_properties = False
        options.threads = 0
        options.debug = False
        options.split_big_subjects = True
        options.near_edge_pools = True
        options.team_min_candidates = 8388608
        with nogil:
            edge_sets_two_layer_pairs(self._impl.get()[0],
                                      partner._impl.get()[0], op, options,
                                      wide, columns)
        return _owned_columns(columns.release(), columns.rows(), wide)


cdef class Region:
    """One flat-engine ``PolygonSet``.

    Notes
    -----
    Polygon ROW ORDER is hull order: row i is the i-th path that owns
    itself, holes travelling with it. :meth:`rings`, :meth:`select` and
    :meth:`count` all count the same way.
    """

    cdef unique_ptr[CPolygonSet] _impl
    cdef readonly uint32_t layer_key
    cdef object _build_counts

    @staticmethod
    cdef Region wrap(unique_ptr[CPolygonSet] ptr, uint32_t layer_key):
        cdef Region out = Region.__new__(Region)
        out._impl = move(ptr)
        out.layer_key = layer_key
        return out

    cdef Region _subset(self, unique_ptr[CPolygonSet] ptr):
        # A selection of this region's polygons, flagged merged when this
        # region is (bridge::mark_subset_merged): unflagged, a later flat
        # edge operation merged it again in place by the tiled engine.
        cdef Region out = Region.wrap(move(ptr), self.layer_key)
        mark_subset_merged(out._impl.get()[0], self._impl.get()[0])
        return out

    @staticmethod
    def from_rings(uint32_t layer_key, x, y, sizes, bint merge=True):
        """A region over a product ring stream.

        Parameters
        ----------
        layer_key : int
            ``layer << 16 | datatype``.
        x, y, sizes : array
            The ragged stream: clockwise outers, holes as keyholes.
        merge : bool, optional
            Merge the rings (merged semantics); otherwise hold them as
            given, the ``join`` carrier.

        Returns
        -------
        Region
            The region.
        """
        xs, ys, ss = _stream(x, y, sizes)
        cdef int64_t[::1] vx = xs
        cdef int64_t[::1] vy = ys
        cdef int64_t[::1] vs = ss
        cdef int64_t dummy = 0
        cdef size_t n = vs.shape[0]
        cdef const int64_t* px = &vx[0] if vx.shape[0] else &dummy
        cdef const int64_t* py = &vy[0] if vy.shape[0] else &dummy
        cdef const int64_t* ps = &vs[0] if n else &dummy
        cdef unique_ptr[CPolygonSet] got
        # The build (and its merge) only reads the three columns, which the
        # memoryviews above keep alive; it runs without the interpreter so
        # other threads' commands go on beside it.
        with nogil:
            got = polygon_set_from_rings(layer_key, px, py, ps, n, merge)
        return Region.wrap(move(got), layer_key)

    @staticmethod
    def from_spans(uint32_t layer_key, x, y, sizes, bint clockwise=False):
        """A MERGED region over a product ring stream, read where it lies.

        Parameters
        ----------
        layer_key : int
            ``layer << 16 | datatype``.
        x, y : numpy.ndarray
            The vertices, int32 or int64 (one width for both): read in
            place, never widened.
        sizes : numpy.ndarray
            int64 vertices per ring; they must add up to ``len(x)``.
        clockwise : bool, optional
            Every ring is already wound as it is to be read (the placement
            tree's projection, ``PlacementTree.project``): hulls clockwise,
            and the holes of a cell merged in its own frame
            counter-clockwise; so no ring's area is taken. Otherwise each
            ring is turned as :meth:`from_rings` turns it.

        Returns
        -------
        Region
            The merged region: path for path what
            ``from_rings(layer_key, x, y, sizes, merge=True)`` builds.

        Raises
        ------
        TypeError
            For columns that are not int32 / int64, or of two widths.
        ValueError
            For columns that are not one-dimensional, of two lengths, a
            negative size, or sizes that do not tile the columns (checked
            in C++ before any ring is read).
        OverflowError
            For an int64 coordinate past +-2**60.

        Notes
        -----
        THE ROUTE'S READ: the int32 columns the placement tree writes
        reach the merge with no int64 copy and no ``Paths64`` of the input
        (``bridge::exact_merge_spans``).
        """
        xs = _integers("x", x, 1)
        ys = _integers("y", y, 1)
        ss = _integers("sizes", sizes, 1)
        if xs.shape[0] != ys.shape[0]:
            raise ValueError(f"ring stream: x and y have {xs.shape[0]} and "
                             f"{ys.shape[0]} vertices")
        if xs.size and xs.dtype != ys.dtype:
            raise TypeError(f"ring stream: x and y share one width, "
                            f"not {xs.dtype} and {ys.dtype}")
        # Another integer width (int16, uint32, ...) is widened once; int32
        # and int64 -- every carrier the product makes -- are read as they are.
        xs = np.ascontiguousarray(
            xs, dtype=xs.dtype if xs.dtype in (np.int32, np.int64) else np.int64)
        ys = np.ascontiguousarray(ys, dtype=xs.dtype)
        ss = np.ascontiguousarray(ss, dtype=np.int64)
        cdef uint64_t fallbacks_before = c_strip_merge_fallbacks()
        cdef uint64_t fallen_rings_before = c_strip_merge_fallback_rings()
        if xs.dtype == np.int32:
            merged = Region._from_spans32(layer_key, xs, ys, ss, clockwise)
        else:
            merged = Region._from_spans64(layer_key, xs, ys, ss, clockwise)
        _warn_if_strips_fell_back(fallbacks_before, fallen_rings_before,
                                  <size_t>ss.shape[0])
        return merged

    @staticmethod
    def split_spans_by_reach(uint32_t layer_key, x, y, sizes, Region partner,
                             uint64_t most_reached, bint clockwise=False,
                             str op=None, bint by_outline=True):
        """A ring stream split by what a small partner's polygons reach.

        Parameters
        ----------
        layer_key : int
            ``layer << 16 | datatype``.
        x, y, sizes : numpy.ndarray
            The ring stream, as :meth:`from_spans` reads it (int32 or int64
            vertices, read in place).
        partner : Region
            The other operand of ``-`` or ``&``, merged.
        most_reached : int
            The most rings the partner may reach for the split to be taken.
        clockwise : bool, optional
            As :meth:`from_spans`.
        op : {None, "and", "not", "near"}, optional
            None answers the split itself; ``"and"`` / ``"not"`` the
            boolean of the stream's merge with ``partner`` from it;
            ``"near"`` the merge of the reached rings alone -- the large
            operand of ``partner & stream`` / ``partner - stream`` cut to
            what the small partner can meet, every far ring left uncopied.
        by_outline : bool, optional
            With ``op``, place a ring whose box meets a partner box by the
            partner's outline (below); False reaches every such ring, the
            split by boxes alone.

        Returns
        -------
        tuple or None
            With ``op`` None, ``(far_rows, reached)``: the rings no box of
            a partner polygon meets, unmerged, one polygon per ring in
            stream order -- they share no point with the partner -- and the
            merge of the other rings, which :meth:`from_spans` over those
            rings alone gives. With ``"and"`` / ``"not"`` (and
            ``by_outline``) a ring a partner box meets but no partner edge is placed by the
            partner's outline, and only the rings across it are reached:
            ``"and"`` answers ``(pieces, view)`` as :meth:`boolean_split`
            answers ``reached & partner`` -- or, when some rings lie wholly
            inside the partner, ``(rows, False)``: those rings as they
            stand, then the pieces, UNMERGED; ``"not"`` answers ``(rows,
            None)``: the far rings as they stand, then the pieces of
            ``reached - partner`` -- UNMERGED rows, the far rows never
            copied, the rings inside the partner dropped. With ``"near"``
            the reached rings' merge, a Region (``by_outline`` is not read:
            every ring a partner box meets is reached). None when more
            than ``most_reached`` rings are reached
            (``bridge::boolean_by_reach_from_spans``).

        Raises
        ------
        TypeError, ValueError, OverflowError
            As :meth:`from_spans`.
        """
        cdef dict codes = {None: 0, "and": 1, "not": 2, "near": 3}
        if op not in codes:
            raise ValueError(f"a boolean by reach is 'and' or 'not', not {op!r}")
        cdef int32_t code = codes[op]
        xs = _integers("x", x, 1)
        ys = _integers("y", y, 1)
        ss = np.ascontiguousarray(_integers("sizes", sizes, 1), dtype=np.int64)
        if xs.shape[0] != ys.shape[0]:
            raise ValueError(f"ring stream: x and y have {xs.shape[0]} and "
                             f"{ys.shape[0]} vertices")
        if xs.size and xs.dtype != ys.dtype:
            raise TypeError(f"ring stream: x and y share one width, "
                            f"not {xs.dtype} and {ys.dtype}")
        xs = np.ascontiguousarray(
            xs, dtype=xs.dtype if xs.dtype in (np.int32, np.int64) else np.int64)
        ys = np.ascontiguousarray(ys, dtype=xs.dtype)
        cdef unique_ptr[CPolygonSet] rows_out
        cdef unique_ptr[CPolygonSet] view_out
        cdef cppbool taken
        cdef cppbool unmerged = False
        cdef const int32_t[::1] x32
        cdef const int32_t[::1] y32
        cdef const int64_t[::1] x64
        cdef const int64_t[::1] y64
        cdef const int64_t[::1] vs = ss
        cdef int32_t dummy32 = 0
        cdef int64_t dummy64 = 0
        cdef size_t rings = vs.shape[0]
        cdef uint64_t vertices = xs.shape[0]
        cdef const int64_t* ps = &vs[0] if rings else &dummy64
        cdef CPolygonSet* other = partner._impl.get()
        cdef uint64_t fallbacks_before = c_strip_merge_fallbacks()
        cdef uint64_t fallen_rings_before = c_strip_merge_fallback_rings()
        if xs.dtype == np.int32:
            x32 = xs
            y32 = ys
            with nogil:
                taken = boolean_by_reach_from_spans(
                    layer_key, &x32[0] if vertices else &dummy32,
                    &y32[0] if vertices else &dummy32, ps, rings, vertices,
                    clockwise, other[0], code, most_reached, by_outline,
                    rows_out, view_out, unmerged)
        else:
            x64 = xs
            y64 = ys
            with nogil:
                taken = boolean_by_reach_from_spans(
                    layer_key, &x64[0] if vertices else &dummy64,
                    &y64[0] if vertices else &dummy64, ps, rings, vertices,
                    clockwise, other[0], code, most_reached, by_outline,
                    rows_out, view_out, unmerged)
        _warn_if_strips_fell_back(fallbacks_before, fallen_rings_before,
                                  rings)
        if not taken:
            return None
        rows_region = Region.wrap(move(rows_out), layer_key)
        if code == 3:
            return rows_region
        if unmerged:
            return rows_region, False
        if view_out.get() == NULL:
            return rows_region, None
        return rows_region, Region.wrap(move(view_out), layer_key)

    @staticmethod
    cdef Region _from_spans32(uint32_t layer_key, const int32_t[::1] x,
                              const int32_t[::1] y, const int64_t[::1] sizes,
                              bint clockwise):
        # from_spans() at int32: pointers to the caller's own buffers.
        cdef int32_t dummy = 0
        cdef int64_t no_size = 0
        cdef const int32_t* px = &x[0] if x.shape[0] else &dummy
        cdef const int32_t* py = &y[0] if y.shape[0] else &dummy
        cdef const int64_t* ps = &sizes[0] if sizes.shape[0] else &no_size
        cdef size_t rings = <size_t>sizes.shape[0]
        cdef uint64_t vertices = <uint64_t>x.shape[0]
        cdef unique_ptr[CPolygonSet] got
        cdef CFlatBuildCounts counts
        cdef Region out
        # Reads the caller's buffers only (held by the memoryviews), so it
        # runs without the interpreter.
        with nogil:
            got = polygon_set_from_spans(layer_key, px, py, ps, rings,
                                         vertices, clockwise, &counts)
        out = Region.wrap(move(got), layer_key)
        out._build_counts = (counts.polygons, counts.points)
        return out

    @staticmethod
    cdef Region _from_spans64(uint32_t layer_key, const int64_t[::1] x,
                              const int64_t[::1] y, const int64_t[::1] sizes,
                              bint clockwise):
        # from_spans() at int64: as _from_spans32.
        cdef int64_t dummy = 0
        cdef int64_t no_size = 0
        cdef const int64_t* px = &x[0] if x.shape[0] else &dummy
        cdef const int64_t* py = &y[0] if y.shape[0] else &dummy
        cdef const int64_t* ps = &sizes[0] if sizes.shape[0] else &no_size
        cdef size_t rings = <size_t>sizes.shape[0]
        cdef uint64_t vertices = <uint64_t>x.shape[0]
        cdef unique_ptr[CPolygonSet] got
        cdef CFlatBuildCounts counts
        cdef Region out
        with nogil:
            got = polygon_set_from_spans(layer_key, px, py, ps, rings,
                                         vertices, clockwise, &counts)
        out = Region.wrap(move(got), layer_key)
        out._build_counts = (counts.polygons, counts.points)
        return out

    @staticmethod
    def from_merged_rings(uint32_t layer_key, x, y, sizes):
        """A MERGED region held from rings that are a merge's answer already.

        Parameters
        ----------
        layer_key : int
            ``layer << 16 | datatype``.
        x, y, sizes : numpy.ndarray
            int64 columns: per polygon its hull clockwise, then its holes
            counter-clockwise; the polygons disjoint and apart (a merge's
            answer, placed -- the hierarchical read merge's flat view).

        Returns
        -------
        Region
            The region, flagged merged: one path per ring, the holes'
            owners and the islands' parents found by containment. No union
            runs, so rings that are NOT a merge's answer make a region whose
            merged flag is wrong.

        Raises
        ------
        ValueError
            For columns of two lengths or sizes that do not tile them.
        OverflowError
            For a coordinate past +-2**60.
        """
        cdef int64_t[::1] vx = np.ascontiguousarray(x, dtype=np.int64)
        cdef int64_t[::1] vy = np.ascontiguousarray(y, dtype=np.int64)
        cdef int64_t[::1] vs = np.ascontiguousarray(sizes, dtype=np.int64)
        if vx.shape[0] != vy.shape[0]:
            raise ValueError(f"ring stream: x and y have {vx.shape[0]} and "
                             f"{vy.shape[0]} vertices")
        cdef int64_t dummy = 0
        cdef const int64_t* px = &vx[0] if vx.shape[0] else &dummy
        cdef const int64_t* py = &vy[0] if vy.shape[0] else &dummy
        cdef const int64_t* ps = &vs[0] if vs.shape[0] else &dummy
        cdef size_t n = vs.shape[0]
        cdef uint64_t nv = vx.shape[0]
        cdef unique_ptr[CPolygonSet] ptr
        with nogil:
            ptr = polygon_set_from_merged_rings(layer_key, px, py, ps, n, nv)
        return Region.wrap(move(ptr), layer_key)

    @staticmethod
    def empty(uint32_t layer_key):
        """A region holding nothing.

        Returns
        -------
        Region
            The empty region.
        """
        cdef unique_ptr[CPolygonSet] ptr
        ptr.reset(new CPolygonSet(layer_key))
        return Region.wrap(move(ptr), layer_key)

    def rings(self):
        """The polygons as a product ring stream.

        Returns
        -------
        tuple of numpy.ndarray
            ``(x, y, sizes)`` int64: one clockwise ring per polygon, its
            holes stitched in as keyholes, no cut's landing rounded onto a
            sloped edge (see :meth:`vertex_keyhole_rings`, the same rings
            under a work bound).
        """
        cdef CRingStream out
        rings_from_polygon_set(self._impl.get()[0], out)
        return (_copy64(out.x), _copy64(out.y), _copy64(out.sizes))

    def vertex_keyhole_rings(self, uint64_t max_work=0):
        """The polygons as :meth:`rings`, every keyhole cut ending on a vertex.

        Parameters
        ----------
        max_work : int, optional
            The most work any one polygon joined hole by hole may take, in
            contour vertex visits (its holes x its vertices); 0, the
            default, sets no bound.

        Returns
        -------
        tuple of numpy.ndarray or None
            ``(x, y, sizes)`` int64: one clockwise ring per polygon, its
            holes joined in by cuts, as :meth:`rings`; None when a polygon
            would take more than ``max_work`` (nothing is joined past it).

        Notes
        -----
        NO LANDING IS ROUNDED, here as in :meth:`rings`: both write the
        stream of ``ring_stream`` with vertex cuts (``bridge/rings.cpp``).
        A polygon whose cuts all land on the grid (no holes, or no edge
        sloped other than at 45 degrees) keeps the row cuts from each
        hole's leftmost vertex. A polygon with a hole and an edge at any
        other angle is joined by cuts that end on a vertex, exactly on an
        edge, or at an end of the sloped edge they meet; a hole whose row
        cut would land strictly between two grid points is joined to a
        contour vertex instead. So the ring merged again is the polygon
        exactly -- what a reader that takes one ring per polygon and merges
        it back (the hierarchical context pass) needs. The one difference
        from :meth:`rings` is the bound: past ``max_work`` this returns
        None, where :meth:`rings` has no bound. Cost: O(holes x vertices)
        for each polygon joined hole by hole, plus the stream (16 B per
        vertex, 8 B per ring).
        """
        cdef CRingStream out
        if not vertex_keyhole_rings_from_polygon_set(self._impl.get()[0], out, max_work):
            return None
        x = _copy64(out.x)
        vector[int64_t]().swap(out.x)
        y = _copy64(out.y)
        vector[int64_t]().swap(out.y)
        return x, y, _copy64(out.sizes)

    def hull_and_hole_rings(self):
        """The polygons as a ring stream with no hole stitched.

        Returns
        -------
        tuple of numpy.ndarray
            ``(x, y, sizes)`` int64: per polygon, in row order, its hull
            clockwise, then each of its holes as a ring of its own,
            counter-clockwise (wound against the hull). Read back by
            ``Region.from_spans(key, x, y, sizes, clockwise=True)``, which
            takes every ring as it is wound, it is these polygons' merge.

        Notes
        -----
        NO KEYHOLE TO RE-MERGE: a hole stitched into its hull and merged
        again is lost where its corners touch other holes -- the union files
        it as a polygon of its own, of negative area, which the merge drops
        -- and the hull comes back filled. Here a hole is a ring the union
        reads as one. Memory: the stream, 16 B per vertex and 8 B per ring,
        as :meth:`rings`; each C++ column is freed once copied.
        """
        cdef CRingStream out
        hull_and_hole_rings_from_polygon_set(self._impl.get()[0], out)
        x = _copy64(out.x)
        vector[int64_t]().swap(out.x)
        y = _copy64(out.y)
        vector[int64_t]().swap(out.y)
        return x, y, _copy64(out.sizes)

    def exportable(self):
        """Whether :meth:`rings` can stitch every hole into its hull.

        Returns
        -------
        bool
            False when a hole's cut meets no edge of its own hull -- the
            hole is not inside it, and ``rings`` would refuse.
        """
        return rings_exportable(self._impl.get()[0], NULL)

    def with_stranded_holes_placed(self):
        """This region with each hull routed through a hole corner it misses.

        A hole the export cannot place (``exportable`` is False) can have a
        corner just outside its hull, within the pixel of a hull edge that
        the reference's snapping bends through that corner: that corner is
        inserted into the hull edge. A hole still not placed after that --
        one filed under one hull while it lies across two hulls that touch
        at a point -- is placed by merging its polygon, and every polygon
        whose box touches it, again under the positive fill rule (not for a
        region carrying output properties). Asked only after
        ``exportable`` said no.

        Returns
        -------
        Region or None
            A new region with those corners inserted and those polygons
            merged again, or None when neither was done; this one is not
            changed.
        """
        cdef unique_ptr[CPolygonSet] placed = with_stranded_holes_placed(
            self._impl.get()[0])
        if placed.get() == NULL:
            return None
        return Region.wrap(move(placed), self.layer_key)

    def count(self):
        """How many polygons.

        Returns
        -------
        int
            The hull count.
        """
        return polygon_count(self._impl.get()[0])

    def build_counts(self):
        """Counts recorded by a span build, without scanning the result.

        Returns
        -------
        tuple or None
            Hulls and all ring vertices, or None for other builders.
        """
        return self._build_counts

    def vertex_count(self):
        """How many vertices, every ring counted -- the edges of its rings.

        Returns
        -------
        int
            The vertex count; one pass over the rings, no allocation.
        """
        return ring_vertex_count(self._impl.get()[0])

    def is_empty(self):
        """Whether the region holds no path at all.

        Returns
        -------
        bool
            True for an empty region; one pass-free check.
        """
        return self._impl.get().path_count() == 0

    def bbox(self):
        """The bounding box in dbu.

        Returns
        -------
        tuple or None
            ``(min_x, min_y, max_x, max_y)``, or None when empty.
        """
        cdef CBBox box = self._impl.get().bbox()
        if box.is_empty():
            return None
        return (box.min_x, box.min_y, box.max_x, box.max_y)

    def area(self):
        """The covered area, dbu squared.

        Returns
        -------
        float
            The total area.
        """
        return self._impl.get().total_area_dbu2()

    def exact_area(self):
        """The exact covered area of this MERGED region, square dbu.

        Returns
        -------
        int or None
            Per polygon, its hull's doubled shoelace less its holes',
            floored to half, summed (``bridge::exact_area_dbu2``) -- the
            product's area reduction over the same polygons. None when the
            region has no topology or the total exceeds int64.

        Notes
        -----
        A merged region's polygons share no area, so this is the area of
        the point set. Work O(vertices) in C++; nothing is copied.
        """
        cdef int64_t area = 0
        if not exact_area_dbu2(self._impl.get()[0], area):
            return None
        return int(area)

    def window_areas(self, origin, count, size, step):
        """Twice this MERGED region's area inside every window of a grid.

        Parameters
        ----------
        origin : tuple of int
            The first window's lower left corner, dbu.
        count : tuple of int
            ``(nx, ny)``, each at least 1.
        size, step : tuple of int
            The window and the pitch, dbu; ``0 < step <= size``.

        Returns
        -------
        numpy.ndarray or None
            int64, shape ``(nx, ny)``: window ``(i, j)``, whose lower left
            corner is ``origin + (i * step_x, j * step_y)``, holds twice the
            region's area inside it, square dbu
            (``bridge::window_twice_areas``). None when the region has no
            topology, the grid is malformed or too large, or a value leaves
            int64.

        Notes
        -----
        Exact on rectilinear polygons; a sloped edge's share is rounded once
        per window. Work per edge: the columns it spans times the rows it
        passes through; memory 48 B per window per thread, nothing per
        polygon.
        """
        cdef CWindowGrid grid
        cdef vector[int64_t] twice
        cdef cppbool answered
        grid.ox, grid.oy = int(origin[0]), int(origin[1])
        grid.nx, grid.ny = int(count[0]), int(count[1])
        grid.sw, grid.sh = int(size[0]), int(size[1])
        grid.px, grid.py = int(step[0]), int(step[1])
        with nogil:
            answered = window_twice_areas(self._impl.get()[0], grid, twice)
        if not answered:
            return None
        return _copy64(twice).reshape(grid.nx, grid.ny)

    def select(self, rows):
        """The polygons at the given rows.

        Parameters
        ----------
        rows : array-like
            Row positions.

        Returns
        -------
        Region
            The selection, holes included.
        """
        cdef int64_t[::1] view = np.ascontiguousarray(rows, dtype=np.int64)
        cdef int64_t dummy = 0
        cdef size_t n = view.shape[0]
        cdef const int64_t* data = &view[0] if n else &dummy
        return self._subset(select_polygons(self._impl.get()[0], data, n))

    def extent_rows(self, str which, lo, hi, bint hi_inclusive, bint negate):
        """The rows whose bounding box measures inside (or outside) a window.

        Parameters
        ----------
        which : {"width", "height", "min", "max"}
            The box's x extent, its y extent, or the smaller or the larger
            of the two.
        lo, hi : int or None
            The window's bounds in dbu, inside int64; None drops the term.
        hi_inclusive : bool
            The exact form: ``extent <= hi`` instead of ``extent < hi``.
        negate : bool
            The ``without_`` form: the rows outside the window.

        Returns
        -------
        numpy.ndarray
            int64 row positions (hull order, as :meth:`select` takes
            them), ascending.

        Raises
        ------
        ValueError
            For a measure that is not one of the four.

        Notes
        -----
        One pass over the paths, the hull's box being the polygon's
        (``bridge::polygon_rows_by_extent``); 8 B per kept row, nothing per
        polygon read.
        """
        cdef int code = _BOX_EXTENT.get(which, -1)
        if code < 0:
            raise ValueError(f"extent_rows: which is one of "
                             f"{sorted(_BOX_EXTENT)}, not {which!r}")
        cdef CBoxExtent extent = <CBoxExtent>code
        cdef cppbool has_lo = lo is not None
        cdef cppbool has_hi = hi is not None
        cdef int64_t low = 0 if lo is None else lo
        cdef int64_t high = 0 if hi is None else hi
        cdef vector[int64_t] rows
        with nogil:
            rows = polygon_rows_by_extent(self._impl.get()[0], extent, has_lo,
                                          low, has_hi, high, hi_inclusive,
                                          negate)
        return _copy64(rows)

    def rows_of(self, Region subset):
        """Where the polygons of a selection of this region sit in it.

        Parameters
        ----------
        subset : Region
            A selection of this region's polygons.

        Returns
        -------
        numpy.ndarray
            int64, one row (hull order) per polygon of ``subset``, in its
            order; -1 for a polygon that is not one of this region's.
        """
        cdef vector[int64_t] rows = subset_rows(self._impl.get()[0],
                                                subset._impl.get()[0])
        return _copy64(rows)

    def selection_rows(self, Region subset):
        """The rows of this region a selection of it kept, ascending.

        Parameters
        ----------
        subset : Region
            A selection of this region's polygons.

        Returns
        -------
        numpy.ndarray or None
            int64 rows (hull order), ascending, each once; None when a
            polygon of ``subset`` is not one of this region's.
        """
        cdef cppbool found = False
        cdef vector[int64_t] rows
        with nogil:
            rows = selection_rows(self._impl.get()[0], subset._impl.get()[0], found)
        if not found:
            return None
        return _copy64(rows)

    def rows_near(self, Region partner):
        """The polygons of this MERGED region that may meet a partner's.

        Parameters
        ----------
        partner : Region
            A merged region.

        Returns
        -------
        numpy.ndarray
            int64 rows (hull order), ascending: every polygon but those whose
            box shares no point with the box of any partner polygon, which
            therefore share no point with the partner
            (``bridge::polygon_rows_near``; a holed polygon counts as near).
        """
        cdef vector[int64_t] rows = polygon_rows_near(self._impl.get()[0],
                                                      partner._impl.get()[0])
        return _copy64(rows)

    def rows_in_reach(self, Region partner, int64_t reach, int64_t most=-1,
                      bint whole_clusters=True, int64_t sloped_reach=-1):
        """The rows a partner's edges reach, and those the merge joins to them.

        Parameters
        ----------
        partner : Region
            The other layer of a two-layer distance check.
        reach : int
            How far, in dbu: every edge of ``partner`` reaches the rows
            whose box meets that edge's box grown by ``reach``.
        most : int, optional
            When >= 0, a partner reaching more than ``most`` rows is
            answered as reaching every row, the pass stopping there (no
            clustering): the answer to "more than ``most``?" for the cost
            of the box test. -1 (the default) asks no such question.
        whole_clusters : bool, optional
            False returns the reached rows, and the rows that can cross
            their sloped edges near the partner, without the rest the
            merge joins to them: their merge covers, within the reach of
            the partner's edges, exactly what the whole merge covers, with
            its edges there where the whole merge's lie -- up to a dbu
            where the union clamps a crossing into a scanbeam that far
            rows' vertices make (``bridge::rows_within_reach``).
        sloped_reach : int, optional
            The reach of a sloped partner edge, when >= 0; -1 (the
            default) is ``reach``. A square-metric check passes its value
            times sqrt(2), rounded up, plus one: its region around a
            sloped edge reaches that far along an axis.

        Returns
        -------
        numpy.ndarray
            int64 rows (hull order), ascending. With ``whole_clusters``:
            the reached rows and every row the merge puts in one cluster
            with one of them, so that merging only these gives, polygon
            for polygon, what merging all of them gives there. Without:
            the reached rows and the rows whose box meets one of their
            sloped edges' boxes in the reach, whose merge is the whole
            merge within the reach only. Either way every row once more
            than ``most`` are reached (``bridge::rows_within_reach``).

        Raises
        ------
        ValueError
            For a negative reach.
        """
        cdef vector[int64_t] rows = rows_in_reach(self._impl.get()[0],
                                                  partner._impl.get()[0],
                                                  reach, most, whole_clusters,
                                                  sloped_reach)
        return _copy64(rows)

    def near_partner_edges(self, Region partner, int64_t reach,
                           int64_t sloped_reach=-1, int64_t most_vertices=-1):
        """The polygons of this MERGED region a partner's edges reach, whole.

        Parameters
        ----------
        partner : Region
            The other layer of a two-layer distance check.
        reach : int
            dbu: a polygon is kept when its box meets the box of a partner
            edge grown by ``reach``.
        sloped_reach : int, optional
            The growth of a sloped partner edge's box, when >= 0; -1 (the
            default) is ``reach`` (see :meth:`rows_in_reach`).
        most_vertices : int, optional
            When >= 0, reached hulls of more than this many vertices in all
            answer None, the pass stopping there. -1 (the default) asks no
            bound.

        Returns
        -------
        Region or None
            The kept polygons as they stand, holes with their hulls, in
            this region's order and flagged merged as it is; None when the
            selection decides nothing (past ``most_vertices``, a region carrying
            properties or source provenance, a partner past a box grid) and
            the whole region is to be read
            (``bridge::polygons_near_partner_edges``).

        Raises
        ------
        ValueError
            For a negative reach.

        Notes
        -----
        Memory: 1 B per path of this region and 40 B per partner edge,
        transient, then the kept polygons' copy.
        """
        cdef unique_ptr[CPolygonSet] kept
        with nogil:
            kept = polygons_near_partner_edges(self._impl.get()[0],
                                               partner._impl.get()[0], reach,
                                               sloped_reach, most_vertices)
        if kept.get() == NULL:
            return None
        return self._subset(move(kept))

    def labels_from_rings(self, x, y, sizes, ring_labels):
        """A label per polygon of this merged region, read from its source rings.

        Parameters
        ----------
        x, y, sizes : array-like
            The ring stream this region was merged from (product
            convention), int64-compatible.
        ring_labels : array-like
            int64, one label per ring -- a net id: rings that touch carry
            one label.

        Returns
        -------
        numpy.ndarray
            int64, one label per polygon row (hull order): that of a ring
            whose closed area holds one of the polygon's vertices
            (``bridge::polygon_labels_from_rings``).

        Raises
        ------
        ValueError
            For sizes that do not tile the stream, or a label count other
            than the ring count.
        ArithmeticError
            When some polygon's every vertex misses every ring (a merge
            that rounded them all).
        OverflowError
            For more rings than one box index holds.
        """
        xs, ys, ss = _stream(x, y, sizes)
        cdef int64_t[::1] vx = xs
        cdef int64_t[::1] vy = ys
        cdef int64_t[::1] vs = ss
        cdef int64_t[::1] vl = np.ascontiguousarray(ring_labels,
                                                    dtype=np.int64)
        if vl.shape[0] != vs.shape[0]:
            raise ValueError("labels_from_rings: one label per ring")
        cdef int64_t dummy = 0
        cdef size_t n = vs.shape[0]
        cdef uint64_t nv = vx.shape[0]
        cdef const int64_t* px = &vx[0] if nv else &dummy
        cdef const int64_t* py = &vy[0] if nv else &dummy
        cdef const int64_t* ps = &vs[0] if n else &dummy
        cdef const int64_t* pl = &vl[0] if n else &dummy
        cdef vector[int64_t] labels
        with nogil:
            labels = polygon_labels_from_rings(self._impl.get()[0], px, py,
                                               ps, n, nv, pl)
        return _copy64(labels)

    def boolean(self, Region other, str op):
        """A two-operand boolean.

        Parameters
        ----------
        other : Region
            The second operand.
        op : {"and", "not", "or", "xor", "join"}
            Which one; ``join`` concatenates without merging.

        Returns
        -------
        Region
            The answer, merged.

        Notes
        -----
        NOT THE GEOMETRY CORE'S BooleanEngine: that one tiles above 2,048
        items and a stitched seam can leave vertices in the rings. The
        four booleans run the exact clustered union of
        ``src/kernel/bridge/exact.hpp`` instead.
        """
        cdef CPolygonSet* me = self._impl.get()
        cdef CPolygonSet* it = other._impl.get()
        cdef dict codes = {"and": 1, "not": 2, "or": 3, "xor": 4}
        if op in codes:
            return Region.wrap(boolean_exact(me[0], it[0], codes[op]),
                               self.layer_key)
        if op == "join":
            return Region.wrap(me.join(it[0]), self.layer_key)
        raise ValueError(f"unknown boolean {op!r}")

    def join_consumed(self, Region other):
        """``boolean(other, "join")``, both operands released into the answer.

        Parameters
        ----------
        other : Region
            The second operand; it may be this region itself.

        Returns
        -------
        Region
            The same polygons in the same order, holes and properties as
            ``boolean(other, "join")`` answers.

        Notes
        -----
        FOR OPERANDS MADE FOR THE JOIN ALONE: each operand's paths are moved
        into the answer and the operand is emptied, so the geometry is held
        once where the copying join held it twice (both operands and the
        answer). Never for a region a layer still holds -- after the call
        both operands are empty.
        """
        cdef CPolygonSet* me = self._impl.get()
        cdef vector[CPolygonSet*] others
        others.push_back(other._impl.get())
        return Region.wrap(me.join_many(others, True), self.layer_key)

    def join_apart(self, Region other):
        """Two merged regions that never touch, side by side, still merged.

        Parameters
        ----------
        other : Region
            The second region; it must share no point with this one (the
            caller's guarantee -- not checked).

        Returns
        -------
        Region
            Both regions' polygons, holes kept as they are, flagged merged
            when both operands are: the merge of two regions apart is their
            concatenation, so nothing is merged again.

        Notes
        -----
        NO RING EXPORT: the paths and their hole links are copied as they
        are. Re-merging the stitched rings of :meth:`rings` instead can fill
        a hole whose corners are polygons kissing at a point. Costs one copy
        of both operands' paths.
        """
        cdef CPolygonSet* me = self._impl.get()
        cdef CPolygonSet* it = other._impl.get()
        cdef bint merged = me.is_merge_normalized() and it.is_merge_normalized()
        cdef Region out = Region.wrap(me.join(it[0]), self.layer_key)
        if merged:
            # the subset flag's rule holds for a join of disjoint merged sets
            mark_subset_merged(out._impl.get()[0], me[0])
        return out

    def boolean_split(self, Region other, str op):
        """A two-operand boolean, and its merged view where that differs.

        Parameters
        ----------
        other : Region
            The second operand.
        op : {"and", "not", "or", "xor"}
            Which one.

        Returns
        -------
        tuple
            ``(pieces, merged)``: the pieces -- KLayout's answer, which
            keeps pieces touching at a point apart -- and the same pieces
            stitched where they touch, which a merged-semantics reader
            must see; ``merged`` is None when the pieces are their own
            merged view.
        """
        cdef dict codes = {"and": 1, "not": 2, "or": 3, "xor": 4}
        if op not in codes:
            raise ValueError(f"unknown boolean {op!r}")
        cdef int32_t code = codes[op]
        cdef CPolygonSet* me = self._impl.get()
        cdef CPolygonSet* it = other._impl.get()
        cdef pair[unique_ptr[CPolygonSet], unique_ptr[CPolygonSet]] got
        # Only reads both operands (kept alive by self and other).
        with nogil:
            got = boolean_exact_split(me[0], it[0], code)
        pieces = Region.wrap(move(got.first), self.layer_key)
        if got.second.get() == NULL:
            return pieces, None
        return pieces, Region.wrap(move(got.second), self.layer_key)

    def is_rectilinear(self):
        """Whether every polygon has only horizontal and vertical edges.

        Returns
        -------
        bool
            True when no polygon is non-rectilinear.
        """
        cdef unique_ptr[CPolygonSet] sloped = self._impl.get().non_rectilinear()
        return polygon_count(sloped.get()[0]) == 0

    def merged(self):
        """This region merged, by one exact untiled union.

        Returns
        -------
        Region
            A new merged region; this one is not changed.
        """
        return Region.wrap(merged_exact(self._impl.get()[0]), self.layer_key)

    def boolean_tiled(self, Region other, str op):
        """A boolean by the geometry core's own tiled BooleanEngine.

        Returns
        -------
        Region
            The answer. For measurement against :meth:`boolean` only.
        """
        cdef CPolygonSet* me = self._impl.get()
        cdef CPolygonSet* it = other._impl.get()
        if op == "and":
            return Region.wrap(me.boolean_and(it[0]), self.layer_key)
        if op == "not":
            return Region.wrap(me.boolean_not(it[0]), self.layer_key)
        if op == "or":
            return Region.wrap(me.boolean_or(it[0]), self.layer_key)
        return Region.wrap(me.boolean_xor(it[0]), self.layer_key)

    def merged_tiled(self):
        """This region merged IN PLACE by the geometry core's own tiled merge.

        Returns
        -------
        Region
            ``self``. For measurement against :meth:`merged` only: the
            route never calls it (a stitched seam can leave vertices).
        """
        self._impl.get().ensure_merge_normalized()
        return self

    def holes(self):
        """The holes, as polygons.

        Returns
        -------
        Region
            One positive polygon per hole, unmerged (not flagged merged).

        Notes
        -----
        NOT THE GEOMETRY CORE'S ``PolygonSet::holes``, which copies each
        hole path as it stands: a negative ring that owns itself, read
        inside out by everything after it (``holes().sized(+d)`` shrank).
        """
        cdef CPolygonSet* me = self._impl.get()
        cdef unique_ptr[CPolygonSet] got
        with nogil:
            got = holes_exact(me[0])
        return Region.wrap(move(got), self.layer_key)

    def sized(self, int64_t dx, int64_t dy, int32_t mode):
        """This MERGED region offset by whole dbu, answered merged.

        Parameters
        ----------
        dx, dy : int
            The offsets in dbu, already rounded; equal for ``sized(d)``,
            both negative for a shrink.
        mode : int
            The corner mode: 0 diamond, 1 octagon, 2 square, 3 acute,
            4 no_limit (``bridge/sizer.hpp``).

        Returns
        -------
        tuple
            ``(rows, refusal)``: the sized rows -- overlaps fused, rows
            touching at a point kept apart, as KLayout's sizing answers
            them -- and 0; or None and the reason this sizer did not
            answer (1 mixed signs, 2 coordinate range, 3 a shrink without
            polygon owners), which the caller counts before taking the
            sizing another way.
        """
        cdef int32_t refusal = 0
        cdef CPolygonSet* me = self._impl.get()
        cdef unique_ptr[CPolygonSet] got
        # Only reads the operand (kept alive by self).
        with nogil:
            got = sized_exact(me[0], dx, dy, mode, &refusal)
        if got.get() == NULL:
            return None, refusal
        return Region.wrap(move(got), self.layer_key), 0

    def with_holes(self, int64_t lo, int64_t hi, bint negate):
        """Polygons by hole count, ``lo <= count <= hi``.

        Returns
        -------
        Region
            The selection, or its complement with ``negate``.
        """
        if negate:
            return self._subset(self._impl.get().without_holes(lo, hi))
        return self._subset(self._impl.get().with_holes(lo, hi))

    def with_area(self, double lo, double hi):
        """Polygons whose integer area ``A`` (the floored half of the doubled
        shoelace, hull less holes) lies in ``lo <= A < hi``.

        Parameters
        ----------
        lo, hi : float
            The window in dbu**2, ``lo <= hi``; integers below 2**53 are exact.

        Returns
        -------
        Region
            The selection.
        """
        return self._subset(self._impl.get().with_area(lo, hi))

    def with_area_ratio(self, double lo, double hi, bint negate):
        """Polygons by bbox-area over area, both bounds inclusive.

        Returns
        -------
        Region
            The selection, or its complement with ``negate``.
        """
        if negate:
            return self._subset(self._impl.get().without_area_ratio(lo, hi))
        return self._subset(self._impl.get().with_area_ratio(lo, hi))

    def with_bbox_aspect_ratio(self, double lo, double hi, bint negate):
        """Polygons by bbox longer-over-shorter side, both inclusive.

        Returns
        -------
        Region
            The selection, or its complement with ``negate``.
        """
        if negate:
            return self._subset(
                self._impl.get().without_bbox_aspect_ratio(lo, hi))
        return self._subset(self._impl.get().with_bbox_aspect_ratio(lo, hi))

    def ongrid(self, int64_t gx, int64_t gy):
        """The vertices off the grid, as point edges.

        Parameters
        ----------
        gx, gy : int
            Grid in dbu; zero switches an axis off.

        Returns
        -------
        Edges
            One degenerate edge per offending vertex.
        """
        return Edges.wrap(self._impl.get().ongrid(gx, gy), self.layer_key)

    def corners(self, double lo, double hi, bint negate):
        """The corners whose interior angle is in ``[lo, hi)``.

        Parameters
        ----------
        lo, hi : float
            Degrees, interior angle: 90 a convex right corner, 270 a
            concave one.
        negate : bool
            The corners outside the window.

        Returns
        -------
        tuple of Edges
            ``(incoming, outgoing)`` in the geometry core's direction --
            one row per corner, row i of each forming one corner.
        """
        cdef CCornerOptions options
        options.min_angle_deg = lo if lo > 0.0 else 0.0
        options.max_angle_deg = hi if hi > 0.0 else 0.0
        options.absolute = False
        options.negative = negate
        options.interior_angle_mode = True
        options.half_open_max = True
        cdef pair[unique_ptr[CEdgeSet], unique_ptr[CEdgeSet]] got = \
            corner_edge_pairs(self._impl.get()[0], options)
        return (Edges.wrap(move(got.first), self.layer_key),
                Edges.wrap(move(got.second), self.layer_key))

    def interacting(self, other, int64_t lo, int64_t hi, bint negate):
        """Polygons by how many of ``other``'s they interact with.

        Parameters
        ----------
        other : Region or Edges
            The second operand.
        lo, hi : int
            The count window, both inclusive.
        negate : bool
            The ``not_interacting`` form.

        Returns
        -------
        Region
            The selection.
        """
        cdef CPolygonSet* me = self._impl.get()
        cdef Region region
        cdef Edges edges
        if isinstance(other, Region):
            region = <Region>other
            if negate:
                return Region.wrap(
                    me.not_interacting(region._impl.get()[0], lo, hi),
                    self.layer_key)
            return Region.wrap(
                me.interacting(region._impl.get()[0], lo, hi),
                self.layer_key)
        edges = <Edges?>other
        if negate:
            return Region.wrap(
                me.not_interacting(edges._impl.get()[0], lo, hi),
                self.layer_key)
        return Region.wrap(me.interacting(edges._impl.get()[0], lo, hi),
                           self.layer_key)

    def covering(self, Region other, int64_t lo, int64_t hi, bint negate):
        """Polygons by how many of ``other``'s they wholly cover.

        Parameters
        ----------
        other : Region
            The argument, merged.
        lo, hi : int
            The count window, both inclusive, ``0 <= lo <= hi``.
        negate : bool
            The ``not_covering`` form: the polygons the window rejects.

        Returns
        -------
        Region
            The selection: copies of this region's polygons, in its order.

        Notes
        -----
        ``filtering/polygon_relation``'s cover count: an argument polygon
        counts for a polygon of this (merged) region when the two share
        area and none of it lies outside this region; a polygon sharing
        area with an argument polygon that sticks out of the region, or
        that also shares area with another of its polygons, covers nothing
        (count 0). Pairs found by the boolean engine's intersection of the
        two edge sets, so a polygon that only touches the argument is no
        pair at all. Memory: the pair list (8 B a pair), the protrusion
        flags (1 B an argument polygon) and the answer's polygons.
        """
        cdef CPolygonSet* me = self._impl.get()
        if negate:
            return Region.wrap(me.not_covering(other._impl.get()[0], lo, hi),
                               self.layer_key)
        return Region.wrap(me.covering(other._impl.get()[0], lo, hi),
                           self.layer_key)

    def sharing_area(self, Region other, bint negate):
        """Polygons by whether they share AREA with ``other``.

        Parameters
        ----------
        other : Region
            The second operand, merged.
        negate : bool
            False: the polygons sharing non-zero area with ``other``
            (``not_outside``). True: the polygons sharing none
            (``outside``) -- a polygon that only touches ``other`` along an
            edge or at a point is in this answer.

        Returns
        -------
        Region
            The selection: copies of this region's polygons, in its order.

        Notes
        -----
        The rows :meth:`rows_sharing_area` answers, selected; where it
        decides nothing, the geometry core's relation: a uniform grid over
        ``other``'s rings, then each polygon of this region, in parallel,
        tested exactly against the rings its box meets; memory, the grid
        (one entry per ring per cell it covers) plus the answer's polygons.
        """
        cdef CPolygonSet* me = self._impl.get()
        rows = self.rows_sharing_area(other, negate)
        if rows is not None:
            return self.select(rows)
        if negate:
            return Region.wrap(me.outside(other._impl.get()[0]),
                               self.layer_key)
        return Region.wrap(me.not_outside(other._impl.get()[0]),
                           self.layer_key)

    def rows_sharing_area(self, Region other, bint negate):
        """The rows of the polygons sharing AREA with ``other``, or none.

        Parameters
        ----------
        other : Region
            The second operand, merged.
        negate : bool
            False: the rows sharing non-zero area with ``other``
            (``not_outside``); True: those sharing none (``outside``).

        Returns
        -------
        numpy.ndarray or None
            int64 rows (hull order), ascending -- or None when this test
            decides nothing (either region not flagged merged, or past a box
            grid's limit), and :meth:`sharing_area` asks the geometry core's
            relation instead.

        Notes
        -----
        ``bridge::rows_sharing_area``: under the reference tool's grid rule
        (crossings off the grid rounded onto it, the edges near them bent),
        a rectilinear polygon by its edges and one inner point against the
        polygons of ``other`` near it, any other polygon by one intersection
        with the paths of ``other`` near it. On a
        GF180 caravel (caravel_180014fb, deep) the relation answered
        ``main_contact.not_outside(comp)`` -- 8.2 million merged contacts
        -- in 5,336-5,435 CPU-s, this in 18-20. Memory: 1 B per path and
        8 B per hole of this region while it runs, the box grid over
        ``other``'s polygons and an edge index per polygon of it with more
        than 64 edges; 8 B per answer row.
        """
        cdef vector[int64_t] rows
        cdef cppbool decided
        cdef CPolygonSet* me = self._impl.get()
        cdef CPolygonSet* it = other._impl.get()
        with nogil:
            decided = rows_sharing_area(me[0], it[0], negate, rows)
        if not decided:
            return None
        return _copy64(rows)

    def to_edges(self):
        """Every edge of every polygon.

        Returns
        -------
        Edges
            The edges, the geometry core's direction, without the geometry
            core's polygon id per edge.

        Notes
        -----
        16 B PER EDGE, NOT 20: nothing the route runs on an edge set reads
        the polygon ids (a route edge layer's ``poly_id`` counts its own
        rows, and ``Edges.from_rows`` never had them), so they are dropped
        as soon as the set is written. Measured on a design of 13.8 M flat
        contacts: 55 M edges, 1,050 MiB with them.
        """
        cdef unique_ptr[CEdgeSet] out = self._impl.get().to_edges(0)
        out.get().drop_polygon_ids()
        return Edges.wrap(move(out), self.layer_key)

    def clip_edges(self, Edges edges, str keep):
        """Edges cut at this MERGED region, the pieces ``keep`` names.

        Parameters
        ----------
        edges : Edges
            The edges to cut.
        keep : {"inside_part", "outside_part", "and", "not"}
            Which pieces stay: strictly inside; not strictly inside (on the
            outline or outside); inside or on; strictly outside
            (``bridge/edge_clip.hpp``).

        Returns
        -------
        Edges
            The kept pieces, each edge's in order from its start, under the
            edges' layer key.

        Raises
        ------
        ValueError
            For an unknown ``keep``.
        RuntimeError
            When the region has more rings, or a ring more edges, than one
            box index holds (``std::length_error``); the caller falls back.
        MemoryError
            When an allocation fails while the edges are cut
            (``std::bad_alloc``, carried out of the worker threads); nothing
            is left half-written, and the caller falls back.
        """
        cdef int code = _CLIP_KEEP.get(keep, -1)
        if code < 0:
            raise ValueError(f"clip_edges: keep is one of {sorted(_CLIP_KEEP)}, "
                             f"not {keep!r}")
        cdef CEdgeClipKeep mode = <CEdgeClipKeep>code
        cdef unique_ptr[CEdgeSet] out
        with nogil:
            out = clip_edges_to_region(edges._impl.get()[0],
                                       self._impl.get()[0], mode)
        return Edges.wrap(move(out), edges.layer_key)

    def kernel_edge_count(self):
        """Collect this region's edges as the distance kernels read them.

        Returns
        -------
        int
            The edge count. The rows themselves are released at once: this
            exists to measure the in-memory collection
            (``bridge::collect_kernel_edges``) against the geometry core's
            own :meth:`to_edges`, which the kernels no longer use.
        """
        cdef CKernelEdges edges
        with nogil:
            collect_kernel_edges(self._impl.get()[0], edges)
        return edges.count

    def kernel_edges(self):
        """This region's edges exactly as the distance kernels read them.

        Returns
        -------
        rows : numpy.ndarray
            ``(edges, 4)`` -- x1, y1, x2, y2 in the region's own ring
            order, interior to the LEFT of each edge -- int32 when every
            coordinate fits it, else int64.
        polygon_ids : numpy.ndarray
            int32 polygon row per edge (a hole's edges carry its hull's).

        Notes
        -----
        One collection (``bridge::collect_kernel_edges``: polygon by
        polygon, zero-length edges dropped) and one copy into numpy:
        16 B per edge at int32 plus 4 B for its id. Written for a device
        path of the distance checks that took these rows into Python
        instead of re-deriving them from rings; the device lane
        (``src/kernel/checks/lane``) is now called from C++ with the edges
        the CPU kernels read, and nothing in the package calls this.
        """
        cdef CKernelEdges edges
        with nogil:
            collect_kernel_edges(self._impl.get()[0], edges)
        cdef int64_t n = edges.count
        cdef int32_t[::1] id_view
        cdef int32_t[:, ::1] narrow_view
        cdef int64_t[:, ::1] wide_view
        ids = np.empty(n, dtype=np.int32)
        rows = np.empty((n, 4), dtype=np.int64 if edges.wide else np.int32)
        if n == 0:
            return rows, ids
        id_view = ids
        memcpy(&id_view[0], edges.polygon_ids.data(), n * sizeof(int32_t))
        if edges.wide:
            wide_view = rows
            memcpy(&wide_view[0, 0], edges.wide_rows.data(), n * 4 * sizeof(int64_t))
        else:
            narrow_view = rows
            memcpy(&narrow_view[0, 0], edges.narrow_rows.data(), n * 4 * sizeof(int32_t))
        return rows, ids

    def distance_pairs(self, Region other, str subject_faces,
                       str partner_faces, str pool,
                       int64_t d, bint inclusive, bint different_polygons,
                       str metric, double angle_limit, str zero_distance,
                       int64_t min_projection, int64_t max_projection,
                       bint shielded, bint whole_edges, bint wide,
                       bint split_big_subjects=True, bint near_edge_pools=True,
                       int64_t team_min_candidates=8388608,
                       str net_match="any", subject_nets=None,
                       partner_nets=None, int64_t lane_budget=0,
                       unsigned int rect_modes=0, bint negative=False):
        """A positive distance check of this region, as marker columns.

        Parameters
        ----------
        other : Region or None
            The intruder region of a two-layer check; None for a single-
            layer one (``pool`` "self" or "intra").
        subject_faces, partner_faces : {"material", "empty"}
            Across which side this region's edge and its partner's edge
            face each other: width is material / material, space empty /
            empty, enclosing material / empty, enclosed empty / material.
        pool : {"two_layer", "self", "intra"}
            Which edges a subject polygon is checked against: the other
            layer's, every polygon of this layer, or its own edges only.
        d : int
            The rule value in dbu, at least 0.
        inclusive : bool
            ``<=`` rather than ``<``: the value plus one dbu.
        different_polygons : bool
            Pair edges of two different polygons only.
        metric : {"euclidian", "square", "projection"}
        angle_limit : float
            Degrees; 90 is the default.
        zero_distance : str
            ``never``, ``touching``, ``collinear_touching``, ``overlapping``
            or ``always``.
        min_projection, max_projection : int
            The projection window in dbu, ``[min, max)``; ``max < 0`` is
            open.
        shielded : bool
            Run the shielding pass.
        whole_edges : bool
            Report whole edges rather than their near parts.
        wide : bool
            int64 columns (an int64 run), else int32.
        split_big_subjects, near_edge_pools : bool, optional
            How the work is spread, never the answer: a polygon with very
            many edges is run by a thread team, and a hollow polygon (a
            frame, a ring) gathers its pool near its edges. False
            reproduces the earlier schedule -- for measurement and for the
            tests that prove both give the same rows.
        team_min_candidates : int, optional
            The estimated pass-0 candidate visits from which a big polygon
            is worth a thread team; 0 forces the team (tests).
        net_match : {"any", "same", "different"}, optional
            The net constraint (``props_eq`` / ``props_ne``): a subject
            polygon meets only the polygons of its own net ("same") or of
            another net ("different") -- as partners and as shields; under
            "different" its intra-polygon pairs are dropped too, and in the
            "self" pool a pair is dropped only when a shield stands in both
            of its polygons' views (``checks::NetMatch``). Pools "self" and
            "two_layer" only.
        subject_nets, partner_nets : array-like of int64, optional
            Under a constraint, the net of every polygon row of this
            region and of ``other`` (a two-layer check); ignored otherwise.
        lane_budget : int, optional
            Device bytes a "self" pool check may use in the device lane
            (:func:`lane_configure`); 0, the default, runs the CPU kernels
            alone. Never the answer: the lane answers the subject polygons
            it can decide and the CPU kernels the rest, and the rows are
            the CPU kernels' rows as a set (their order may differ).

        Returns
        -------
        numpy.ndarray
            ``(8, rows)``: first edge x1 y1 x2 y2, second edge x1 y1 x2 y2
            per marker, interior to the RIGHT of each edge (the product's
            clockwise reading). The array owns the C++ block; nothing was
            copied after the kernels' own rows.

        Raises
        ------
        KeyError
            For a word that is not one of the above.
        ValueError
            For a distance the kernels refuse (not finite, past 2**61) or
            an angle limit outside [0, 180].

        Notes
        -----
        THE EDGES NEVER LEAVE C++: both regions' edges are collected in
        memory from the merged handles (``bridge::collect_kernel_edges``),
        handed to the kernels as spans, and released before the answer is
        written. The GIL is released for the whole call.
        """
        cdef CCheckOptions options
        cdef CPairColumns columns
        cdef vector[int64_t] mine_nets, their_nets
        cdef const vector[int64_t]* mine_ptr = NULL
        cdef const vector[int64_t]* their_ptr = NULL
        cdef CPolygonSet* intruder = NULL
        cdef CPolygonSet* subject = self._impl.get()
        cdef CCompareOp op = <CCompareOp>(1 if inclusive else 0)
        # through a C int: the codes are scoped enums, which Cython cannot
        # convert from a Python int itself
        options.subject_faces = <CFacingSide><int>_FACING[subject_faces]
        options.partner_faces = <CFacingSide><int>_FACING[partner_faces]
        options.pool = _POOLS[pool]
        options.rule_dbu = <double>d
        options.one_dbu = 1.0
        options.different_polygons = different_polygons
        options.metric = <CMetric><int>_METRICS[metric]
        options.angle_limit_deg = angle_limit
        options.zero_distance = <CZeroDistance><int>_ZERO_DISTANCE[zero_distance]
        options.min_proj_dbu = min_projection
        options.max_proj_dbu = max_projection
        options.with_shielding = shielded
        options.whole_edges = whole_edges
        options.rect_modes = rect_modes
        options.negative = negative
        options.return_source_ids = False
        options.different_properties = False
        options.net_match = <CNetMatch><int>_NET_MATCH[net_match]
        options.threads = 0
        options.debug = False
        options.split_big_subjects = split_big_subjects
        options.near_edge_pools = near_edge_pools
        options.team_min_candidates = team_min_candidates
        options.lane_budget_bytes = lane_budget
        if other is not None:
            intruder = other._impl.get()
        if (intruder == NULL) != (options.pool != 0):
            raise ValueError("distance_pairs: a two-layer pool needs the other "
                             "region, a single-layer pool none")
        if net_match != "any":
            _fill64(mine_nets, subject_nets)
            mine_ptr = &mine_nets
            if intruder != NULL:
                _fill64(their_nets, partner_nets)
                their_ptr = &their_nets
        with nogil:
            region_distance_pairs(subject[0], intruder, op, options, wide,
                                  columns, mine_ptr, their_ptr)
        return _owned_columns(columns.release(), columns.rows(), wide)


# ---------------------------------------------------------------- hierarchy

cdef extern from "hier/index.hpp" namespace "davinci::hier":
    # a shared, read-only placement table (std::shared_ptr; empty = none)
    cdef cppclass CSharedPlacements "davinci::hier::SharedPlacements":
        CSharedPlacements()

    cdef cppclass CRowsView "davinci::hier::RowsView":
        const void* x
        const void* y
        cppbool coords64
        const int64_t* sizes
        const int64_t* cell
        int64_t n

    cdef cppclass CHierarchyView "davinci::hier::HierarchyView":
        int64_t cell_count
        vector[int64_t] tops
        const int64_t* s_parent
        const int64_t* s_child
        const int64_t* s_code
        const int64_t* s_x
        const int64_t* s_y
        int64_t n_sref
        const int64_t* a_parent
        const int64_t* a_child
        const int64_t* a_code
        const int64_t* a_x
        const int64_t* a_y
        const int64_t* a_cols
        const int64_t* a_rows
        const int64_t* a_cx
        const int64_t* a_cy
        const int64_t* a_rx
        const int64_t* a_ry
        int64_t n_aref


cdef extern from "hier/two_layer.hpp" namespace "davinci::hier":
    cdef cppclass CTwoLayerOptions "davinci::hier::TwoLayerOptions":
        int64_t reach
        cppbool use_band
        cppbool partners
        cppbool cut_partners
        cppbool share_lattices
        int threads

    cdef cppclass CTwoLayerStats "davinci::hier::TwoLayerStats":
        int64_t cells
        int64_t occurrences
        int64_t contexts
        int64_t empty_occurrences
        int64_t own_shapes
        int64_t band_shapes
        int64_t flat_shapes
        int64_t nodes
        int64_t lattices
        int64_t lattice_members
        int64_t lattice_keyed
        int64_t lattice_shared
        int64_t big_rows
        int64_t big_tiles
        int64_t crossing_local
        int64_t crossing_contexts
        int64_t crossing_occurrences
        int64_t twins_local
        int64_t twin_contexts
        int64_t twin_occurrences
        int64_t tie_contexts
        int64_t silent_occurrences
        int64_t held_enclosed
        int64_t held_not
        int64_t near_local
        int64_t space_duplicates
        double t_index
        double t_local
        double t_contexts
        double t_enclosed
        double t_not
        double t_emit
        double t_space

    cdef cppclass CTwoLayer "davinci::hier::TwoLayer":
        CTwoLayer(const CHierarchyView& h, const CRowsView& subject,
                  const CRowsView& intruder,
                  const CTwoLayerOptions& options) except + nogil
        void enclosed_cmp(cppbool le, const CCheckOptions& o,
                          vector[int64_t]& first,
                          vector[int64_t]& second) except + nogil
        void space_cmp(cppbool le, const CCheckOptions& o,
                       vector[int64_t]& first,
                       vector[int64_t]& second) except + nogil
        void not_(vector[int64_t]& x, vector[int64_t]& y,
                  vector[int64_t]& sizes) except + nogil
        int64_t not_rows() except + nogil
        const CTwoLayerStats& stats()
        int64_t reach()
        cppbool exact()


cdef extern from "bridge/corner_marks.hpp" namespace "davinci::bridge":
    void c_corner_marks32 "davinci::bridge::corner_marks_per_frame"(
        uint32_t layer_key, const int32_t* x, const int32_t* y, const int64_t* sizes,
        size_t ring_count, uint64_t vertex_count, const int64_t* ring_frame, uint32_t wanted,
        int64_t half, vector[CRingStream]& answers, vector[int64_t]& frames) except + nogil
    void c_corner_marks64 "davinci::bridge::corner_marks_per_frame"(
        uint32_t layer_key, const int64_t* x, const int64_t* y, const int64_t* sizes,
        size_t ring_count, uint64_t vertex_count, const int64_t* ring_frame, uint32_t wanted,
        int64_t half, vector[CRingStream]& answers, vector[int64_t]& frames) except + nogil


#: The turns a corner window can name exactly, in the kernel's bit order.
_EXACT_TURN_BITS = (-180.0, -135.0, -90.0, -45.0, 0.0, 45.0, 90.0, 135.0, 180.0)


def corner_marks_per_frame(uint32_t layer_key, x, y, sizes, frame, angles, int64_t half=1):
    """The deep ``corners``' markers, frame by frame (``bridge/corner_marks.hpp``).

    Parameters
    ----------
    layer_key : int
        ``layer << 16 | datatype``.
    x, y : numpy.ndarray
        The resolved rings' vertices, int32 or int64 (one width), read in place.
    sizes : numpy.ndarray
        int64 vertices per ring; they must add up to ``len(x)``.
    frame : numpy.ndarray
        int64 frame per ring; rings that meet are in one frame already.
    angles : sequence of float
        The wanted turns, each one of the nine with a rational tangent
        (``compute.shapes.exact_turns``).
    half : int, optional
        Half a marker's side, in dbu: 0 .. 2**40 (a marker's corners are the
        vertex +- half, which must neither invert the box nor overflow).

    Returns
    -------
    tuple
        ``((x, y, sizes), ring_frame, 0)``: each frame's merged markers as a
        product ring stream (int64), frames ascending; all empty for no rings.

    Raises
    ------
    ValueError
        For an angle without a rational tangent, a `half` outside 0 .. 2**40,
        columns of two lengths, or sizes that do not tile the vertices (x
        empty with rings, or vertices with no rings, included).
    TypeError
        For columns that are not int32 / int64 or of two widths.
    """
    if half < 0 or half > (1 << 40):
        raise ValueError(f"corner_marks_per_frame: half {half} is outside 0 .. 2**40")
    cdef uint32_t wanted = 0
    for a in angles:                                   # loop-ok: nine at most
        if float(a) not in _EXACT_TURN_BITS:
            raise ValueError(f"corner_marks_per_frame: {a} is not an exact turn")
        wanted |= <uint32_t>(1 << _EXACT_TURN_BITS.index(float(a)))
    xs = np.ascontiguousarray(x)
    ys = np.ascontiguousarray(y)
    ss = np.ascontiguousarray(sizes, dtype=np.int64)
    fs = np.ascontiguousarray(frame, dtype=np.int64)
    if xs.dtype != ys.dtype or xs.dtype not in (np.int32, np.int64):
        raise TypeError("corner_marks_per_frame: x and y must be int32 or int64, one width")
    if xs.shape[0] != ys.shape[0] or fs.shape[0] != ss.shape[0]:
        raise ValueError("corner_marks_per_frame: columns of two lengths")
    if (ss < 0).any() or int(ss.sum()) != xs.shape[0]:
        raise ValueError("corner_marks_per_frame: the sizes do not tile the vertices")
    if not ss.shape[0]:
        return _gather_frames_empty()
    cdef vector[CRingStream] answers
    cdef vector[int64_t] frames
    cdef const int64_t[::1] vs = ss
    cdef const int64_t[::1] vf = fs
    cdef const int64_t* ps = &vs[0]
    cdef const int64_t* pf = &vf[0]
    cdef const int32_t[::1] x32
    cdef const int32_t[::1] y32
    cdef const int64_t[::1] x64
    cdef const int64_t[::1] y64
    cdef const int32_t* px32
    cdef const int32_t* py32
    cdef const int64_t* px64
    cdef const int64_t* py64
    cdef size_t n_rings = <size_t>ss.shape[0]
    cdef uint64_t n_vertices = <uint64_t>xs.shape[0]
    if xs.dtype == np.int32:
        x32 = xs
        y32 = ys
        px32 = &x32[0]
        py32 = &y32[0]
        with nogil:
            c_corner_marks32(layer_key, px32, py32, ps, n_rings, n_vertices, pf, wanted, half,
                             answers, frames)
    else:
        x64 = xs
        y64 = ys
        px64 = &x64[0]
        py64 = &y64[0]
        with nogil:
            c_corner_marks64(layer_key, px64, py64, ps, n_rings, n_vertices, pf, wanted, half,
                             answers, frames)
    return _gather_frames(answers, frames)


def _gather_frames_empty():
    """An empty per-frame answer, as :func:`_gather_frames` shapes one.

    Returns
    -------
    tuple
        ``((x, y, sizes), ring_frame, 0)``, every column empty int64.
    """
    empty = np.zeros(0, dtype=np.int64)
    return (empty, empty.copy(), empty.copy()), empty.copy(), 0


cdef extern from "bridge/edge_extend.hpp" namespace "davinci::bridge":
    cppbool c_extend_edges32 "davinci::bridge::extend_edges<int32_t>"(
        const int32_t* x1, const int32_t* y1, const int32_t* x2, const int32_t* y2,
        int64_t n, int64_t before, int64_t after, int64_t outside, int64_t inside,
        int threads, vector[int32_t]& x, vector[int32_t]& y) except + nogil
    cppbool c_extend_edges64 "davinci::bridge::extend_edges<int64_t>"(
        const int64_t* x1, const int64_t* y1, const int64_t* x2, const int64_t* y2,
        int64_t n, int64_t before, int64_t after, int64_t outside, int64_t inside,
        int threads, vector[int64_t]& x, vector[int64_t]& y) except + nogil


def extend_edges(x1, y1, x2, y2, int64_t before, int64_t after, int64_t outside,
                 int64_t inside, int threads=0):
    """Every edge extruded into a quadrilateral (``bridge/edge_extend.hpp``).

    Parameters
    ----------
    x1, y1, x2, y2 : numpy.ndarray
        Edge endpoints, int32 or int64, one width.
    before, after, outside, inside : int
        The four distances in dbu (``extended``'s b, e, o, i).
    threads : int, optional
        0 = OpenMP's default.

    Returns
    -------
    tuple or None
        ``(x, y)``: four vertices an edge at the input's width, in release
        1.2.0's corner order (``compute.shapes.extend_rings``); None when a
        value leaves the width (the run cannot hold the answer).

    Notes
    -----
    Memory: the answer. Parallel over edges.
    """
    cols = [np.ascontiguousarray(c) for c in (x1, y1, x2, y2)]  # loop-ok: four
    dt = cols[0].dtype
    if dt not in (np.int32, np.int64) or any(c.dtype != dt for c in cols):  # loop-ok: four
        raise TypeError("extend_edges: endpoints must be int32 or int64, one width")
    cdef int64_t n = cols[0].shape[0]
    cdef int32_t[::1] a32
    cdef int32_t[::1] b32
    cdef int32_t[::1] c32
    cdef int32_t[::1] d32
    cdef int64_t[::1] a64
    cdef int64_t[::1] b64
    cdef int64_t[::1] c64
    cdef int64_t[::1] d64
    cdef vector[int32_t] ox32
    cdef vector[int32_t] oy32
    cdef vector[int64_t] ox64
    cdef vector[int64_t] oy64
    cdef cppbool ok
    cdef int32_t z32 = 0
    cdef int64_t z64 = 0
    if n == 0:
        return np.zeros(0, dtype=dt), np.zeros(0, dtype=dt)
    if dt == np.int32:
        a32, b32, c32, d32 = cols
        with nogil:
            ok = c_extend_edges32(&a32[0], &b32[0], &c32[0], &d32[0], n, before, after,
                                  outside, inside, threads, ox32, oy32)
        if not ok:
            return None
        out_x = np.empty(ox32.size(), dtype=np.int32)
        out_y = np.empty(oy32.size(), dtype=np.int32)
        a32 = out_x
        b32 = out_y
        memcpy(&a32[0], ox32.data(), ox32.size() * sizeof(int32_t))
        memcpy(&b32[0], oy32.data(), oy32.size() * sizeof(int32_t))
        return out_x, out_y
    a64, b64, c64, d64 = cols
    with nogil:
        ok = c_extend_edges64(&a64[0], &b64[0], &c64[0], &d64[0], n, before, after,
                              outside, inside, threads, ox64, oy64)
    if not ok:
        return None
    return _copy64(ox64), _copy64(oy64)


cdef extern from "bridge/ring_tidy.hpp" namespace "davinci::bridge":
    void c_tidy_rings32 "davinci::bridge::tidy_rings<int32_t>"(
        const int32_t* x, const int32_t* y, const int64_t* sizes, int64_t rings,
        cppbool compress, cppbool orient, int threads, vector[int32_t]& out_x,
        vector[int32_t]& out_y, vector[int64_t]& out_sizes) except + nogil
    void c_tidy_rings64 "davinci::bridge::tidy_rings<int64_t>"(
        const int64_t* x, const int64_t* y, const int64_t* sizes, int64_t rings,
        cppbool compress, cppbool orient, int threads, vector[int64_t]& out_x,
        vector[int64_t]& out_y, vector[int64_t]& out_sizes) except + nogil


def tidy_rings(x, y, sizes, bint compress=True, bint orient=True, int threads=0):
    """A generated ring stream as a layer stores it (``bridge/ring_tidy.hpp``).

    Parameters
    ----------
    x, y : numpy.ndarray
        The vertices, int32 or int64 (one width for both).
    sizes : array
        Vertices per ring.
    compress : bool, optional
        Drop straight joints (``compute.booleans.compress_collinear``).
    orient : bool, optional
        Wind every ring clockwise (``compute.booleans.orient_negative``).
    threads : int, optional
        0 = OpenMP's default.

    Returns
    -------
    tuple
        ``(x, y, sizes)``: numpy at the input width, int64 sizes -- the
        rings release 1.2.0's Python carrier stored, vertex for vertex.

    Notes
    -----
    Memory: the answer and one byte a vertex. Parallel over rings.
    """
    xs = np.ascontiguousarray(x)
    ys = np.ascontiguousarray(y)
    ss = np.ascontiguousarray(sizes, dtype=np.int64)
    if xs.dtype != ys.dtype or xs.dtype not in (np.int32, np.int64):
        raise TypeError("tidy_rings: x and y must be int32 or int64, one width")
    cdef int64_t rings = ss.shape[0]
    if int(ss.sum()) != xs.shape[0] or ys.shape[0] != xs.shape[0]:
        raise ValueError("tidy_rings: the sizes must add up to the vertices")
    cdef int64_t[::1] vs = ss
    cdef int64_t d64 = 0
    cdef int32_t d32 = 0
    cdef const int64_t* ps = &vs[0] if rings else &d64
    cdef vector[int64_t] osz
    cdef vector[int32_t] ox32
    cdef vector[int32_t] oy32
    cdef vector[int64_t] ox64
    cdef vector[int64_t] oy64
    cdef int32_t[::1] x32
    cdef int32_t[::1] y32
    cdef int64_t[::1] x64
    cdef int64_t[::1] y64
    cdef const int32_t* px32
    cdef const int32_t* py32
    cdef const int64_t* px64
    cdef const int64_t* py64
    if xs.dtype == np.int32:
        x32 = xs
        y32 = ys
        px32 = &x32[0] if xs.shape[0] else &d32
        py32 = &y32[0] if xs.shape[0] else &d32
        with nogil:
            c_tidy_rings32(px32, py32, ps, rings, compress, orient, threads, ox32, oy32, osz)
        out_x = np.empty(ox32.size(), dtype=np.int32)
        out_y = np.empty(oy32.size(), dtype=np.int32)
        if ox32.size():
            x32 = out_x
            y32 = out_y
            memcpy(&x32[0], ox32.data(), ox32.size() * sizeof(int32_t))
            memcpy(&y32[0], oy32.data(), oy32.size() * sizeof(int32_t))
        return out_x, out_y, _copy64(osz)
    x64 = xs
    y64 = ys
    px64 = &x64[0] if xs.shape[0] else &d64
    py64 = &y64[0] if xs.shape[0] else &d64
    with nogil:
        c_tidy_rings64(px64, py64, ps, rings, compress, orient, threads, ox64, oy64, osz)
    return _copy64(ox64), _copy64(oy64), _copy64(osz)


cdef extern from "hier/resolve.hpp" namespace "davinci::hier":
    cdef cppclass CResolvePlan64 "davinci::hier::ResolvePlan<int64_t>":
        int64_t n_cells
        int64_t top
        const int64_t* level
        const int64_t* e_parent
        const int64_t* e_child
        int64_t n_edges
        const uint8_t* vq
        const uint8_t* vm
        int64_t n_single
        const int64_t* s_parent
        const int64_t* s_ref_cell
        const int64_t* s_ref_ct
        const int64_t* s_dx
        const int64_t* s_dy
        int64_t n_array
        const int64_t* a_parent
        const int64_t* a_ref_cell
        const int64_t* a_ref_ct
        const int64_t* a_x
        const int64_t* a_y
        const int64_t* a_cols
        const int64_t* a_rows
        const int64_t* a_csx
        const int64_t* a_csy
        const int64_t* a_rsx
        const int64_t* a_rsy

    cdef cppclass CResolveRows64 "davinci::hier::ResolveRows<int64_t>":
        int64_t n
        const int64_t* x
        const int64_t* y
        const int64_t* sizes
        const int64_t* starts
        const int64_t* cell

    cdef cppclass CResolveAnswer64 "davinci::hier::ResolveAnswer<int64_t>":
        vector[int64_t] x
        vector[int64_t] y
        vector[int64_t] sizes
        vector[int64_t] frame
        vector[int64_t] pid

    void c_resolve_rows64 "davinci::hier::resolve_rows<int64_t>"(
        const CResolvePlan64& plan, const CResolveRows64& rows,
        const int64_t* first, const int64_t* second, int64_t n_pairs,
        const int64_t* lattice, int64_t n_lattice, int threads,
        CResolveAnswer64& out) except + nogil


cdef const int64_t* _i64_ptr(object arr, list keep, int64_t* dummy) except? NULL:
    """A contiguous int64 copy (or view) of ``arr``, kept alive by ``keep``."""
    a = np.ascontiguousarray(arr, dtype=np.int64)
    keep.append(a)
    cdef int64_t[::1] view = a
    return &view[0] if view.shape[0] else dummy


cdef const uint8_t* _u8_ptr(object arr, list keep, uint8_t* dummy) except? NULL:
    """A contiguous uint8 copy (or view) of ``arr``, kept alive by ``keep``."""
    a = np.ascontiguousarray(arr, dtype=np.uint8)
    keep.append(a)
    cdef uint8_t[::1] view = a
    return &view[0] if view.shape[0] else dummy


def resolve_rows(dict plan, dict rows, first, second, lattice, int threads=0):
    """The deep resolve of a stored layer (``hier/resolve.hpp``).

    Parameters
    ----------
    plan : dict
        ``placement.host_plan``'s columns plus ``vq`` / ``vm`` (uint8 quarter
        turn and mirror per variant): ``n_cells``, ``top``, ``level``,
        ``e_parent``, ``e_child``, the ``s_*`` and ``a_*`` placement columns.
    rows : dict
        ``x``, ``y``, ``sizes``, ``starts`` (first vertex per row), ``cell``.
    first, second : array
        The halo map's pairs.
    lattice : array
        ``(k, 3)`` lattice rows ``(p, q, cell)``.
    threads : int, optional
        For the materialise; 0 = OpenMP's default.

    Returns
    -------
    tuple
        ``(x, y, sizes, frame, pid)`` -- int64 numpy arrays, the resolved
        operand's rows in release 1.2.0's order (its ``resolved_operand``;
        ``hier/resolve.hpp``).

    Raises
    ------
    RuntimeError
        Where the resolve cannot settle (a frame a member cannot climb to).
    ValueError
        A pair or lattice row naming a row the layer does not have.

    Notes
    -----
    Computed at int64; the caller narrows to the run's width. Memory: int64
    copies of narrower columns, the copies during the lift (48 B each), then
    the answer.
    """
    cdef list keep = []
    cdef int64_t d64 = 0
    cdef uint8_t d8 = 0
    cdef CResolvePlan64 p
    p.n_cells = int(plan["n_cells"])
    p.top = int(plan["top"])
    p.level = _i64_ptr(plan["level"], keep, &d64)
    p.e_parent = _i64_ptr(plan["e_parent"], keep, &d64)
    p.e_child = _i64_ptr(plan["e_child"], keep, &d64)
    p.n_edges = len(plan["e_parent"])
    p.vq = _u8_ptr(plan["vq"], keep, &d8)
    p.vm = _u8_ptr(plan["vm"], keep, &d8)
    p.n_single = len(plan["s_parent"])
    p.s_parent = _i64_ptr(plan["s_parent"], keep, &d64)
    p.s_ref_cell = _i64_ptr(plan["s_ref_cell"], keep, &d64)
    p.s_ref_ct = _i64_ptr(plan["s_ref_ct"], keep, &d64)
    p.s_dx = _i64_ptr(plan["s_dx"], keep, &d64)
    p.s_dy = _i64_ptr(plan["s_dy"], keep, &d64)
    p.n_array = len(plan["a_parent"])
    p.a_parent = _i64_ptr(plan["a_parent"], keep, &d64)
    p.a_ref_cell = _i64_ptr(plan["a_ref_cell"], keep, &d64)
    p.a_ref_ct = _i64_ptr(plan["a_ref_ct"], keep, &d64)
    p.a_x = _i64_ptr(plan["a_x"], keep, &d64)
    p.a_y = _i64_ptr(plan["a_y"], keep, &d64)
    p.a_cols = _i64_ptr(plan["a_cols"], keep, &d64)
    p.a_rows = _i64_ptr(plan["a_rows"], keep, &d64)
    p.a_csx = _i64_ptr(plan["a_csx"], keep, &d64)
    p.a_csy = _i64_ptr(plan["a_csy"], keep, &d64)
    p.a_rsx = _i64_ptr(plan["a_rsx"], keep, &d64)
    p.a_rsy = _i64_ptr(plan["a_rsy"], keep, &d64)
    cdef CResolveRows64 r
    r.n = len(rows["sizes"])
    r.x = _i64_ptr(rows["x"], keep, &d64)
    r.y = _i64_ptr(rows["y"], keep, &d64)
    r.sizes = _i64_ptr(rows["sizes"], keep, &d64)
    r.starts = _i64_ptr(rows["starts"], keep, &d64)
    r.cell = _i64_ptr(rows["cell"], keep, &d64)
    lat = np.ascontiguousarray(lattice, dtype=np.int64).reshape(-1)
    cdef int64_t n_pairs = len(first)
    if len(second) != n_pairs:
        raise ValueError("resolve_rows: first and second differ in length")
    cdef const int64_t* pf = _i64_ptr(first, keep, &d64)
    cdef const int64_t* ps = _i64_ptr(second, keep, &d64)
    cdef const int64_t* pl = _i64_ptr(lat, keep, &d64)
    cdef int64_t n_lat = lat.shape[0] // 3
    cdef CResolveAnswer64 out
    with nogil:
        c_resolve_rows64(p, r, pf, ps, n_pairs, pl, n_lat, threads, out)
    return (_copy64(out.x), _copy64(out.y), _copy64(out.sizes),
            _copy64(out.frame), _copy64(out.pid))


cdef extern from "hier/halo_map.hpp" namespace "davinci::hier":
    cppbool c_halo_map_columns "davinci::hier::halo_map_columns"(
        const CHierarchyView& h, const CRowsView& rows, int64_t top, int64_t halo,
        int threads, CSharedPlacements placements, vector[int64_t]& first,
        vector[int64_t]& second, vector[int64_t]& lattice, cppbool exact) except + nogil
    uint64_t c_exact_contact_segment_tests "davinci::hier::exact_contact_segment_tests"()


cdef extern from "hier/merge_audit.hpp" namespace "davinci::hier":
    CSharedPlacements build_placement_table "davinci::hier::PlacementTable::build"(
        const CHierarchyView& h) except + nogil

    cdef cppclass CHierBox "davinci::hier::Box":
        int64_t x0
        int64_t y0
        int64_t x1
        int64_t y1

    cdef cppclass CHierIndex "davinci::hier::Index":
        pass

    cdef cppclass CMergeAuditStats "davinci::hier::MergeAuditStats":
        int64_t rows
        int64_t degenerate_rows
        int64_t plain_rows
        int64_t non_rect_rows
        int64_t reached_cells
        int64_t flat_rows
        int64_t item_pairs
        int64_t ties
        int64_t lattice_offsets
        int64_t twins
        int64_t crossings
        int64_t dirty_rows
        int64_t dirty_flat_rows
        double t_index
        double t_audit

    cdef cppclass CMergeAudit "davinci::hier::MergeAudit":
        CMergeAudit(const CHierarchyView& h, const CRowsView& rows,
                    int threads, CSharedPlacements placements) except + nogil
        cppbool isolated()
        cppbool refused()
        const vector[uint8_t]& row_dirty()
        const CMergeAuditStats& stats()
        const vector[CHierBox]& row_boxes()
        const vector[uint8_t]& row_kinds()
        const vector[int64_t]& row_area2()
        const vector[uint8_t]& axis_classes()
        const vector[int64_t]& multiplicity()
        CHierBox image_box() except +
        vector[int64_t] polygon_markers(const int64_t* rows, int64_t count, cppbool grid,
                                        int64_t gx, int64_t gy, double lo, double hi,
                                        cppbool negate) except + nogil
        vector[int64_t] polygon_vertex_counts(const int64_t* rows, int64_t count) except + nogil
        const vector[int32_t]& twin_groups()
        shared_ptr[const CHierIndex] index() except + nogil
        cppbool release_index()
        cppbool index_held()
        size_t index_bytes()
        vector[CHierBox] placed_rows_touching(const vector[CHierBox]& queries,
                                              const uint8_t* keep,
                                              int64_t cap) except + nogil


cdef extern from "hier/hier_merge.hpp" namespace "davinci::hier":
    cdef cppclass CHierMergeStats "davinci::hier::HierMergeStats":
        int64_t stored_rows
        int64_t merged_polygons
        int64_t merged_holes
        int64_t carrying_cells
        int64_t reached_cells
        int64_t item_pairs
        int64_t constellations
        int64_t memo_hits
        int64_t lattice_offsets
        int64_t dual_descents
        int64_t ties
        int64_t window_queries
        int64_t window_hits
        int64_t polygon_pairs
        int64_t touching_pairs
        int64_t marked_polygons
        int64_t largest_descent
        int64_t memo_constellations
        int64_t memo_windows
        int64_t memo_window_refs
        int64_t memo_bytes_held
        int64_t path_nodes
        int64_t pair_records
        int64_t hit_records
        int64_t lattice_records
        int64_t content_cells
        int64_t image_items
        int64_t clusters_unioned
        int64_t union_rings
        int64_t hier_shapes
        int64_t top_shapes
        int64_t placed_polygons
        int64_t top_pooled
        double t_merge
        double t_index
        double t_search
        double t_resolve
        double t_union

    # the view's mode, passed as its number (0 clusters, 1 every polygon
    # resident, 2 the top pool)
    ctypedef int CFlatViewMode "davinci::hier::FlatViewMode"

    cdef cppclass CHierMerge "davinci::hier::HierMerge":
        CHierMerge(const CHierarchyView& h, const CRowsView& rows,
                   uint32_t layer_key, int threads,
                   CSharedPlacements placements, int64_t memo_bytes) except + nogil
        const CHierMergeStats& stats()
        const vector[int64_t]& hull_x()
        const vector[int64_t]& hull_y()
        const vector[int64_t]& hull_sizes()
        const vector[int64_t]& hull_cell()
        const vector[int64_t]& hole_x()
        const vector[int64_t]& hole_y()
        const vector[int64_t]& hole_sizes()
        const vector[int64_t]& hole_owner()
        vector[uint8_t] marks()
        void flat_view(vector[int64_t]& x, vector[int64_t]& y,
                       vector[int64_t]& sizes,
                       CFlatViewMode mode) except + nogil
        unique_ptr[CPolygonSet] flat_region() except + nogil


cdef extern from "hier/bent_merge.hpp" namespace "davinci::hier":
    cdef cppclass CBentPlacements "davinci::hier::BentPlacements":
        const int64_t* parent
        const int64_t* child
        const double* angle
        const double* magnification
        const uint8_t* mirror
        const int64_t* dx
        const int64_t* dy
        const int64_t* instance
        int64_t count

    cdef cppclass CBentRows "davinci::hier::BentRows":
        const int64_t* x
        const int64_t* y
        const int64_t* sizes
        const int64_t* cell
        int64_t rings

    cdef cppclass CBentMergeStats "davinci::hier::BentMergeStats":
        int64_t cells
        int64_t items
        int64_t passed
        int64_t formed
        int64_t lifted
        int64_t pairs_tested
        int64_t contacts
        int64_t shape_pairs
        int64_t roots
        int64_t candidates
        int64_t edge_pairs
        int64_t edge_visits

    void c_bent_merge "davinci::hier::bent_merge"(
        const CBentRows& rows, const CBentPlacements& placements, int64_t cell_count, uint32_t layer_key,
        CRingStream& out, vector[int64_t]& out_cell, CBentMergeStats& stats) except + nogil


def bent_merge(uint32_t layer_key, x, y, sizes, cell, parent, child, angle, magnification, mirror, dx, dy,
               int64_t cell_count, instance=None):
    """One layer's deep merge under bending placements, cluster by cluster (``hier/bent_merge.hpp``).

    Parameters
    ----------
    layer_key : int
        ``layer << 16 | datatype``.
    x, y, sizes, cell : numpy.ndarray
        The rows, each in its cell's own frame: a product ring stream (int64
        vertices, int64 vertices per ring) and the int64 cell of each ring.
    parent, child : numpy.ndarray
        int64, one per placement (an array's members expanded), every
        parent's placements in the order they are read.
    angle, magnification : numpy.ndarray
        float64: each placement's own linear part (not composed).
    mirror : numpy.ndarray
        Truthy where the placement mirrors about the x axis first.
    dx, dy : numpy.ndarray
        int64 displacements in the parent's frame.
    cell_count : int
        One more than the largest cell id.
    instance : numpy.ndarray, optional
        int64, per placement row the placement record it was expanded from
        (an array's members share one value). None: every row is its own
        record. Only the contact of two members of one array reads it.

    Returns
    -------
    tuple
        ``((x, y, sizes), ring_cell, stats)``: the roots' polygons as a
        product ring stream (int64, one clockwise ring per polygon, holes
        keyholed), the cell whose frame each ring is in (ascending), and the
        pass's counts as a dict.
    """
    cdef const int64_t[::1] vx = np.ascontiguousarray(x, dtype=np.int64)
    cdef const int64_t[::1] vy = np.ascontiguousarray(y, dtype=np.int64)
    cdef const int64_t[::1] vs = np.ascontiguousarray(sizes, dtype=np.int64)
    cdef const int64_t[::1] vc = np.ascontiguousarray(cell, dtype=np.int64)
    cdef const int64_t[::1] pp = np.ascontiguousarray(parent, dtype=np.int64)
    cdef const int64_t[::1] pc = np.ascontiguousarray(child, dtype=np.int64)
    cdef const double[::1] pa = np.ascontiguousarray(angle, dtype=np.float64)
    cdef const double[::1] pm = np.ascontiguousarray(magnification, dtype=np.float64)
    cdef const uint8_t[::1] pr = np.ascontiguousarray(np.asarray(mirror) != 0, dtype=np.uint8)
    cdef const int64_t[::1] px = np.ascontiguousarray(dx, dtype=np.int64)
    cdef const int64_t[::1] py = np.ascontiguousarray(dy, dtype=np.int64)
    if vx.shape[0] != vy.shape[0] or vs.shape[0] != vc.shape[0]:
        raise ValueError("bent merge: the row columns differ in length")
    n = pp.shape[0]
    if not (pc.shape[0] == pa.shape[0] == pm.shape[0] == pr.shape[0] == px.shape[0] == py.shape[0] == n):
        raise ValueError("bent merge: the placement columns differ in length")
    if int(np.asarray(vs).sum()) != vx.shape[0]:
        raise ValueError("bent merge: the ring sizes do not tile the vertices")
    cdef const int64_t[::1] pi
    if instance is not None:
        pi = np.ascontiguousarray(instance, dtype=np.int64)
        if pi.shape[0] != n:
            raise ValueError("bent merge: the instance column differs in length")
    cdef int64_t zero = 0
    cdef double dzero = 0.0
    cdef uint8_t bzero = 0
    cdef CBentRows rows
    rows.x = &vx[0] if vx.shape[0] else &zero
    rows.y = &vy[0] if vy.shape[0] else &zero
    rows.sizes = &vs[0] if vs.shape[0] else &zero
    rows.cell = &vc[0] if vc.shape[0] else &zero
    rows.rings = vs.shape[0]
    cdef CBentPlacements pl
    pl.parent = &pp[0] if n else &zero
    pl.child = &pc[0] if n else &zero
    pl.angle = &pa[0] if n else &dzero
    pl.magnification = &pm[0] if n else &dzero
    pl.mirror = &pr[0] if n else &bzero
    pl.dx = &px[0] if n else &zero
    pl.dy = &py[0] if n else &zero
    pl.instance = &pi[0] if (instance is not None and n) else NULL
    pl.count = n
    cdef CRingStream out
    cdef vector[int64_t] out_cell
    cdef CBentMergeStats stats
    with nogil:
        c_bent_merge(rows, pl, cell_count, layer_key, out, out_cell, stats)
    rx = np.asarray(<int64_t[:out.x.size()]> out.x.data()).copy() if out.x.size() else np.empty(0, np.int64)
    ry = np.asarray(<int64_t[:out.y.size()]> out.y.data()).copy() if out.y.size() else np.empty(0, np.int64)
    rs = (np.asarray(<int64_t[:out.sizes.size()]> out.sizes.data()).copy() if out.sizes.size()
          else np.empty(0, np.int64))
    rc = (np.asarray(<int64_t[:out_cell.size()]> out_cell.data()).copy() if out_cell.size()
          else np.empty(0, np.int64))
    counts = {"cells": stats.cells, "items": stats.items, "passed": stats.passed, "formed": stats.formed,
              "lifted": stats.lifted, "pairs_tested": stats.pairs_tested, "contacts": stats.contacts,
              "shape_pairs": stats.shape_pairs, "roots": stats.roots, "candidates": stats.candidates,
              "edge_pairs": stats.edge_pairs, "edge_visits": stats.edge_visits}
    return (rx, ry, rs), rc, counts


cdef extern from "hier/image_relation.hpp" namespace "davinci::hier":
    cdef cppclass CEdgeGrid "davinci::hier::EdgeGrid":
        CEdgeGrid(const CRowsView& rings, int threads, cppbool wound,
                  cppbool union_of_rings) except + nogil
        cppbool union_form()
    cdef cppclass CRowQueries "davinci::hier::RowQueries":
        const int64_t* off
        const int64_t* boxes
    vector[uint8_t] relate_images(const CHierIndex& index, const uint8_t* keep,
                                  const CEdgeGrid& region, int threads,
                                  cppbool closed,
                                  const CRowQueries* queries,
                                  cppbool contexts) except + nogil
    cppbool c_set_image_contexts "davinci::hier::set_image_contexts"(cppbool on)
    void c_image_context_counts "davinci::hier::image_context_counts"(int64_t* out)


def _image_contexts(on):
    """Answer a stored row's images once per local context; FOR TESTS AND A/B RUNS ONLY.

    Relating a layer's placed images to a merged region, or to a partner's
    placed images (``HierIndex.relate_images``) answers the own rows of an
    occurrence the region's edges enter from the edges near them, read in
    the cell's frame (and, for placed images, the winding level at one
    point there): occurrences seeing the same there reuse one answer
    (``hier/image_relation.hpp``). False tests every image again; the
    answers are the same either way.

    Parameters
    ----------
    on : bool
        The new setting.

    Returns
    -------
    bool
        The setting in force before this call.
    """
    return c_set_image_contexts(bool(on))


def _image_context_counts():
    """What the per-context answers have done in this process, for reports and tests.

    Returns
    -------
    dict
        ``keyed`` occurrences whose own rows were keyed by their local
        edges, ``reused`` those answered from a kept key, ``clear`` those
        answered whole because no edge was near their rows, ``answers``
        the own answers reused, ``keys`` the distinct keys kept; all
        counted since the process started.
    """
    cdef int64_t got[5]
    c_image_context_counts(got)
    return dict(keyed=got[0], reused=got[1], clear=got[2], answers=got[3], keys=got[4])


cdef extern from "filtering/polygon_relation.hpp" namespace "davinci::filtering":
    cppbool c_set_streamed_interacting "davinci::filtering::set_streamed_interacting"(cppbool on)
    int64_t c_streamed_interacting_count "davinci::filtering::streamed_interacting_count"()
    int64_t c_streamed_interacting_abandoned "davinci::filtering::streamed_interacting_abandoned_count"()


def _streamed_interacting_abandoned():
    """How many streamed counts were abandoned past their work budget in this process (tests, reports).

    Returns
    -------
    int
        The count since the process started; the prepared relation answered
        each of them (:func:`_streamed_interacting`).
    """
    return c_streamed_interacting_abandoned()


def _streamed_interacting_calls():
    """How many counted selections were answered streamed in this process (tests, reports).

    Returns
    -------
    int
        The count since the process started (:func:`_streamed_interacting`).
    """
    return c_streamed_interacting_count()


def _streamed_interacting(on):
    """Count a large argument streamed in a counted ``interacting``; FOR TESTS AND A/B RUNS ONLY.

    ``Region.interacting`` / its negation with a count window other than
    ``[1, unlimited]``, against an argument of at least 65,536 rings and 8
    times the receiver's, indexes only the receiver and visits each argument
    polygon once (``filtering/polygon_relation.hpp``). False answers through
    the prepared relation of both layers; the answers are the same either way.

    Parameters
    ----------
    on : bool
        The new setting.

    Returns
    -------
    bool
        The setting in force before this call.
    """
    return c_set_streamed_interacting(bool(on))


cdef const int64_t* _i64p(object arr) except? NULL:
    """The data pointer of a contiguous int64 array, NULL when empty.

    Parameters
    ----------
    arr : numpy.ndarray
        C-contiguous int64; the caller keeps it alive while the pointer is
        used.
    """
    cdef int64_t[::1] view = arr
    if view.shape[0] == 0:
        return NULL
    return &view[0]


cdef CRowsView _rows_view(dict rows, list keep) except *:
    """A row view over ``x``, ``y`` (int32 or int64), ``sizes``, ``cell``.

    Parameters
    ----------
    rows : dict
        The four columns; ``sizes`` and ``cell`` are read as int64.
    keep : list
        Receives the contiguous arrays the view points into, which the
        caller holds until the C++ side has copied what it keeps.

    Raises
    ------
    TypeError
        If ``x`` and ``y`` are not both int32 or both int64.
    ValueError
        If the columns' lengths disagree.
    """
    cell = np.ascontiguousarray(rows["cell"], dtype=np.int64)
    if np.shape(rows["sizes"])[0] != cell.shape[0]:
        raise ValueError("hier rows: one cell per row")
    cdef CRowsView rv = _ring_view(rows["x"], rows["y"], rows["sizes"], keep)
    keep.append(cell)
    rv.cell = _i64p(cell)
    return rv


cdef CRowsView _ring_view(object xs, object ys, object ring_sizes, list keep) except *:
    """A view over a ring stream: ``x``, ``y`` (int32 or int64, never widened), ``sizes``.

    Parameters
    ----------
    xs, ys : numpy.ndarray
        The vertices, both int32 or both int64 (viewed as they are when
        contiguous: no copy).
    ring_sizes : numpy.ndarray
        Vertices per ring, read as int64.
    keep : list
        Receives the contiguous arrays the view points into, which the
        caller holds while the C++ side reads them.

    Returns
    -------
    CRowsView
        The view, with no cell column.

    Raises
    ------
    TypeError
        If ``x`` and ``y`` are not both int32 or both int64.
    ValueError
        If the vertex counts do not match ``x`` and ``y``.
    """
    cdef CRowsView rv
    cdef int32_t[::1] x32
    cdef int32_t[::1] y32
    cdef int64_t[::1] x64
    cdef int64_t[::1] y64
    x = np.ascontiguousarray(xs)
    y = np.ascontiguousarray(ys)
    if x.dtype != y.dtype or x.dtype not in (np.int32, np.int64):
        raise TypeError("hier rows: x and y must be both int32 or both int64")
    sizes = np.ascontiguousarray(ring_sizes, dtype=np.int64)
    if int(sizes.sum()) != x.shape[0] or x.shape[0] != y.shape[0]:
        raise ValueError("hier rows: the vertex counts do not match x and y")
    keep.extend((x, y, sizes))
    rv.n = sizes.shape[0]
    rv.sizes = _i64p(sizes)
    rv.cell = NULL
    rv.coords64 = x.dtype == np.int64
    rv.x = NULL
    rv.y = NULL
    if x.shape[0]:
        if rv.coords64:
            x64 = x
            y64 = y
            rv.x = <const void*>&x64[0]
            rv.y = <const void*>&y64[0]
        else:
            x32 = x
            y32 = y
            rv.x = <const void*>&x32[0]
            rv.y = <const void*>&y32[0]
    return rv


cdef CHierarchyView _hierarchy_view(dict hier, list keep) except *:
    """A placement view over the columns of ``hier``.

    Parameters
    ----------
    hier : dict
        ``cell_count``, ``tops`` and the placement columns, int64:
        ``s_parent s_child s_code s_x s_y`` (SREFs) and ``a_parent a_child
        a_code a_x a_y a_cols a_rows a_cx a_cy a_rx a_ry`` (AREF lattices).
    keep : list
        Receives the contiguous arrays the view points into, which the
        caller holds while the C++ side reads them.

    Raises
    ------
    ValueError
        If a placement column's length is not its table's (``s_parent``'s
        for the SREF columns, ``a_parent``'s for the AREF ones).
    """
    cdef CHierarchyView h
    cols = {}
    for name in ("s_parent", "s_child", "s_code", "s_x", "s_y",
                 "a_parent", "a_child", "a_code", "a_x", "a_y",
                 "a_cols", "a_rows", "a_cx", "a_cy", "a_rx", "a_ry"):
        cols[name] = np.ascontiguousarray(hier[name], dtype=np.int64)
        # THE INDEX READS EVERY COLUMN TO ITS TABLE'S LENGTH, taken from
        # the parent column: a shorter one would be read past its end
        table = "s_parent" if name[0] == "s" else "a_parent"
        if cols[name].ndim != 1 \
                or cols[name].shape[0] != cols[table].shape[0]:
            raise ValueError(f"hier placements: {name} has "
                             f"{cols[name].size} values, {table} "
                             f"{cols[table].shape[0]}")
    keep.extend(cols.values())
    h.cell_count = int(hier["cell_count"])
    for t in np.asarray(hier["tops"], dtype=np.int64):
        h.tops.push_back(int(t))
    h.n_sref = cols["s_parent"].shape[0]
    h.s_parent = _i64p(cols["s_parent"])
    h.s_child = _i64p(cols["s_child"])
    h.s_code = _i64p(cols["s_code"])
    h.s_x = _i64p(cols["s_x"])
    h.s_y = _i64p(cols["s_y"])
    h.n_aref = cols["a_parent"].shape[0]
    h.a_parent = _i64p(cols["a_parent"])
    h.a_child = _i64p(cols["a_child"])
    h.a_code = _i64p(cols["a_code"])
    h.a_x = _i64p(cols["a_x"])
    h.a_y = _i64p(cols["a_y"])
    h.a_cols = _i64p(cols["a_cols"])
    h.a_rows = _i64p(cols["a_rows"])
    h.a_cx = _i64p(cols["a_cx"])
    h.a_cy = _i64p(cols["a_cy"])
    h.a_rx = _i64p(cols["a_rx"])
    h.a_ry = _i64p(cols["a_ry"])
    return h


cdef class HierTwoLayer:
    """The hierarchical two-layer driver (``src/kernel/hier/two_layer.hpp``).

    One context pass over a subject and an intruder layer, held in their
    cells' frames, serving ``enclosed`` and ``not``, both answered flat in
    the top cell's frame.

    Parameters
    ----------
    hier : dict
        ``cell_count``, ``tops`` and the placement columns, int64:
        ``s_parent s_child s_code s_x s_y`` (SREFs) and ``a_parent
        a_child a_code a_x a_y a_cols a_rows a_cx a_cy a_rx a_ry``
        (AREF lattices). Codes are orientations 0..7 (rotation + 4 *
        mirror).
    subject, intruder : dict
        Rows: ``x``, ``y`` (int32 or int64), ``sizes``, ``cell`` (int64).
    reach : int
        The context reach in dbu, at least every distance asked.
    use_band : bool, optional
        False computes every placement as if nothing foreign were near
        (the gate's failure proof).
    threads : int, optional
        0 = OpenMP's default.
    partners : bool, optional
        The space form: subject shapes within reach of an own shape are
        its partners (:meth:`space`); every subject row must be a whole
        merged polygon. Such a pass answers only :meth:`space`.
    cut_partners : bool, optional
        With ``partners``: a foreign partner enters a context as its edges
        within reach, the horizontal and vertical ones cut to the cell's
        clip box along their line, so placements that see the same local
        geometry share one context. True (the default) refuses a
        :meth:`space` with ``whole_edges`` or a projection window, which
        read whole edges; build with False for those (edges kept whole).
    share_lattices : bool, optional
        True (the default): an array whose parent occurrence nothing
        outside that parent reaches takes the context keying of the first
        such occurrence of the same placement and parent orientation, so a
        small array inside a cell placed a million times is keyed once.
        False keys every occurrence (the comparison switch).

    Raises
    ------
    ValueError
        If a placement column's length is not its table's (``s_parent``'s
        for the SREF columns, ``a_parent``'s for the AREF ones), or the
        row columns disagree; and for whatever the index refuses.

    Notes
    -----
    The pass copies what it keeps (the rows by cell, the placements as an
    occurrence tree); the caller's arrays are released when the
    constructor returns.
    """

    cdef CTwoLayer* _impl
    cdef list _keep

    def __cinit__(self, dict hier, dict subject, dict intruder,
                  int64_t reach, bint use_band=True, int threads=0,
                  bint partners=False, bint cut_partners=True, bint share_lattices=True):
        self._impl = NULL
        self._keep = []
        cdef CHierarchyView h = _hierarchy_view(hier, self._keep)
        cdef CTwoLayerOptions o
        cdef CRowsView sv
        cdef CRowsView iv
        sv = _rows_view(subject, self._keep)
        iv = _rows_view(intruder, self._keep)
        o.reach = reach
        o.use_band = use_band
        o.partners = partners
        o.cut_partners = cut_partners
        o.share_lattices = share_lattices
        o.threads = threads
        with nogil:
            self._impl = new CTwoLayer(h, sv, iv, o)
        # the pass copied what it keeps and released its views of these
        self._keep = []

    def __dealloc__(self):
        if self._impl != NULL:
            del self._impl

    @property
    def reach(self):
        """The context reach in dbu."""
        return self._impl.reach()

    @property
    def exact(self):
        """Whether every merged subject polygon lies in one occurrence.

        False: a subject shape touches one of another occurrence, and both
        operations refuse (the caller falls back).
        """
        return bool(self._impl.exact())

    def enclosed(self, double rule_dbu, bint le=False,
                 str metric="euclidian", double angle_limit=90.0,
                 str zero_distance="touching", bint shielded=True,
                 bint whole_edges=False, int64_t min_projection=0,
                 int64_t max_projection=-1,
                 unsigned int rect_modes=0, bint negative=False):
        """``subject.enclosed(intruder, d)``, flat.

        Parameters
        ----------
        rule_dbu : float
            The rule value d in dbu, a whole number, at most the reach.
        le : bool, optional
            ``<=`` rather than ``<`` (the value plus one dbu).
        metric, angle_limit, zero_distance, shielded, whole_edges,
        min_projection, max_projection : optional
            As :meth:`Region.distance_pairs`.

        Returns
        -------
        tuple of numpy.ndarray
            ``(first, second)``, ``(n, 4)`` int64 each, clockwise
            (interior to the right of each edge), top cell's frame.

        Raises
        ------
        KeyError
            For a word that is not one of the distance checks'.
        ValueError
            For a distance beyond the reach.
        RuntimeError
            When the pass is not exact (a subject cluster crosses an
            occurrence boundary).
        """
        cdef CCheckOptions o
        cdef vector[int64_t] first
        cdef vector[int64_t] second
        o.rule_dbu = rule_dbu
        o.one_dbu = 1.0
        o.metric = <CMetric><int>_METRICS[metric]
        o.angle_limit_deg = angle_limit
        o.zero_distance = <CZeroDistance><int>_ZERO_DISTANCE[zero_distance]
        o.min_proj_dbu = min_projection
        o.max_proj_dbu = max_projection
        o.with_shielding = shielded
        o.whole_edges = whole_edges
        o.rect_modes = rect_modes
        o.negative = negative
        with nogil:
            self._impl.enclosed_cmp(le, o, first, second)
        return (_copy64(first).reshape(-1, 4), _copy64(second).reshape(-1, 4))

    def space(self, double rule_dbu, bint le=False,
              str metric="euclidian", double angle_limit=90.0,
              str zero_distance="touching", bint shielded=True,
              bint whole_edges=False, int64_t min_projection=0,
              int64_t max_projection=-1, int64_t lane_budget=0,
              int64_t lane_min_edges=0,
              unsigned int rect_modes=0, bint negative=False):
        """``subject.space(d)``, flat, on a pass built with ``partners``.

        Parameters
        ----------
        rule_dbu : float
            The rule value d in dbu, a whole number; d (plus one dbu with
            ``le``) at most the reach.
        le : bool, optional
            ``<=`` rather than ``<`` (the value plus one dbu).
        metric, angle_limit, zero_distance, shielded, whole_edges,
        min_projection, max_projection : optional
            As :meth:`Region.distance_pairs`.
        lane_budget, lane_min_edges : int, optional
            The device lane (:func:`lane_configure`) for the pass's problems
            of at least ``lane_min_edges`` edges, with ``lane_budget``
            device bytes each; 0 (the default) keeps every problem on the
            CPU kernels. Never the answer, as for
            :meth:`Region.distance_pairs`.

        Returns
        -------
        tuple of numpy.ndarray
            ``(first, second)``, ``(n, 4)`` int64 each, clockwise
            (interior to the right of each edge), top cell's frame; each
            pair once, the smaller edge (by x1, y1, x2, y2) first.

        Raises
        ------
        KeyError
            For a word that is not one of the distance checks'.
        ValueError
            For a distance beyond the reach; for ``whole_edges`` or a
            projection window on a pass built with ``cut_partners``.
        RuntimeError
            When the pass is not exact, or was built without partners.

        Notes
        -----
        Memory: every pair is found from both of its shapes, so the peak is
        about 200 B per distinct pair (the found rows 128 B, their order
        8 B, the answer 64 B; 194 B measured on 2.0 million pairs), and the
        answer holds 64 B per pair until it is copied out.
        """
        cdef CCheckOptions o
        cdef vector[int64_t] first
        cdef vector[int64_t] second
        o.rule_dbu = rule_dbu
        o.one_dbu = 1.0
        o.metric = <CMetric><int>_METRICS[metric]
        o.angle_limit_deg = angle_limit
        o.zero_distance = <CZeroDistance><int>_ZERO_DISTANCE[zero_distance]
        o.min_proj_dbu = min_projection
        o.max_proj_dbu = max_projection
        o.with_shielding = shielded
        o.whole_edges = whole_edges
        o.rect_modes = rect_modes
        o.negative = negative
        o.lane_budget_bytes = lane_budget
        o.lane_min_edges = lane_min_edges
        with nogil:
            self._impl.space_cmp(le, o, first, second)
        return (_copy64(first).reshape(-1, 4), _copy64(second).reshape(-1, 4))

    def not_(self):
        """``subject - intruder``, flat.

        Returns
        -------
        tuple of numpy.ndarray
            ``(x, y, sizes)``, int64: outers clockwise, holes keyholed.

        Raises
        ------
        RuntimeError
            When the pass is not exact.
        """
        cdef vector[int64_t] x
        cdef vector[int64_t] y
        cdef vector[int64_t] sizes
        with nogil:
            self._impl.not_(x, y, sizes)
        return (_copy64(x), _copy64(y), _copy64(sizes))

    def not_rows(self):
        """The number of rows :meth:`not_` would answer, flat.

        Counted per context and occurrence, without writing a vertex; the
        not itself is computed (if not held yet) and kept for the
        :meth:`not_` that may follow.

        Returns
        -------
        int
            ``len(sizes)`` of :meth:`not_`'s answer.

        Raises
        ------
        RuntimeError
            When the pass is not exact.
        """
        cdef int64_t rows
        with nogil:
            rows = self._impl.not_rows()
        return int(rows)

    def stats(self):
        """Counts and phase times of the pass.

        Returns
        -------
        dict
            The occurrence-tree and context counts, the crossing / twin /
            tie counts, the answers held, and the phase times in seconds
            (``src/kernel/hier/two_layer.hpp``, ``TwoLayerStats``).
        """
        cdef const CTwoLayerStats* s = &self._impl.stats()
        return {"cells": s.cells, "occurrences": s.occurrences,
                "contexts": s.contexts,
                "empty_occurrences": s.empty_occurrences,
                "own_shapes": s.own_shapes, "band_shapes": s.band_shapes,
                "flat_shapes": s.flat_shapes, "nodes": s.nodes,
                "lattices": s.lattices, "lattice_members": s.lattice_members,
                "lattice_keyed": s.lattice_keyed,
                "lattice_shared": s.lattice_shared,
                "big_rows": s.big_rows, "big_tiles": s.big_tiles,
                "crossing_local": s.crossing_local,
                "crossing_contexts": s.crossing_contexts,
                "crossing_occurrences": s.crossing_occurrences,
                "twins_local": s.twins_local,
                "twin_contexts": s.twin_contexts,
                "twin_occurrences": s.twin_occurrences,
                "tie_contexts": s.tie_contexts,
                "silent_occurrences": s.silent_occurrences,
                "held_enclosed": s.held_enclosed, "held_not": s.held_not,
                "near_local": s.near_local,
                "space_duplicates": s.space_duplicates,
                "t_index": s.t_index,
                "t_local": s.t_local, "t_contexts": s.t_contexts,
                "t_enclosed": s.t_enclosed, "t_not": s.t_not,
                "t_space": s.t_space}


cdef class _AuditColumn:
    """A read-only buffer over one of a merge audit's per-row vectors.

    ``numpy.asarray`` of it is a VIEW of the C++ vector, not a copy; the
    array's base is this object, which holds the audit, so the vector lives
    as long as any array over it. The audit never changes its vectors once
    built, so the view stays valid.
    """

    cdef object _owner
    cdef const void* _data
    cdef Py_ssize_t _shape[2]
    cdef Py_ssize_t _strides[2]
    cdef int _ndim
    cdef bytes _format

    @staticmethod
    cdef _AuditColumn over(object owner, const void* data, Py_ssize_t rows,
                           Py_ssize_t width, Py_ssize_t itemsize, bytes fmt):
        # rows x width items of `itemsize` bytes, C order; width 1 = 1-D
        cdef _AuditColumn out = _AuditColumn.__new__(_AuditColumn)
        out._owner = owner
        out._data = data
        out._ndim = 1 if width == 1 else 2
        out._shape[0] = rows
        out._shape[1] = width
        out._strides[0] = itemsize * width
        out._strides[1] = itemsize
        out._format = fmt
        return out

    def __getbuffer__(self, Py_buffer* buffer, int flags):
        if flags & PyBUF_WRITABLE:
            raise BufferError("an audit column is read-only")
        buffer.buf = <void*>self._data
        buffer.obj = self
        buffer.len = self._shape[0] * self._strides[0]
        buffer.readonly = 1
        buffer.itemsize = self._strides[self._ndim - 1]
        buffer.format = self._format
        buffer.ndim = self._ndim
        buffer.shape = self._shape
        buffer.strides = self._strides
        buffer.suboffsets = NULL
        buffer.internal = NULL

    def __releasebuffer__(self, Py_buffer* buffer):
        pass


cdef class PlacementTable:
    """A layout's placement records, built once and shared by the indexes over them.

    Parameters
    ----------
    hier : dict
        As :class:`HierMergeAudit`'s (only the placement columns are read,
        during the build).

    Raises
    ------
    ValueError
        For what the index refuses (a placement outside the cell table, a
        lattice past its budgets).

    Notes
    -----
    The records do not depend on any layer, so every
    :class:`HierMergeAudit` of one layout may take the same table instead of
    building its own: 72 B a placement held once (an IHP block of 8.4 M
    placements: about 575 MiB per audited layer otherwise). An audit keeps
    the table alive; this object may be dropped (it supports weak
    references, for a cache that does not hold the table).
    """

    cdef CSharedPlacements _impl
    cdef object __weakref__

    def __cinit__(self, dict hier):
        cdef list keep = []
        cdef CHierarchyView h = _hierarchy_view(hier, keep)
        with nogil:
            self._impl = build_placement_table(h)


cdef class ImageRegion:
    """A region's edges binned once, to relate placed images to (``EdgeGrid``).

    Parameters
    ----------
    x, y, sizes : numpy.ndarray
        The region's rings: x and y both int32 or both int64 (read at their
        own width, never widened), ``sizes`` per ring. A merged region's
        export (outers one way round, holes keyholed), or with ``wound`` its
        hulls and holes as rings of their own (``Region.hull_and_hole_rings``).
    threads : int, optional
        0 = OpenMP's default.
    wound : bool, optional
        The rings are hulls clockwise and holes counter-clockwise, each with
        the region on its right.
    unmerged : bool, optional
        With ``wound``: the rings may abut, overlap and nest (each placed
        image of a stored layer, never merged); the region is their union.

    Raises
    ------
    ValueError
        When the rings run both ways round, the grid would pass its budget,
        the region spans 2^32 or more on an axis, or ``unmerged`` is asked
        without ``wound``.

    Notes
    -----
    Built once, related to any number of row sets
    (:meth:`HierMergeAudit.relate_to`). The rings are read during the build
    only. Memory: 16 B an edge, 4 B per bin entry, 8 B a bin (12 in the union
    form, plus 4 B a ring and 4 B per ring-bin entry).
    """

    cdef CEdgeGrid* _impl

    def __cinit__(self, x, y, sizes, int threads=0, bint wound=False, bint unmerged=False):
        self._impl = NULL
        if unmerged and not wound:
            raise ValueError("ImageRegion: unmerged rings must be wound")
        cdef list keep = []
        cdef CRowsView rv = _ring_view(x, y, sizes, keep)
        try:
            with nogil:
                self._impl = new CEdgeGrid(rv, threads, wound, unmerged)
        except (RuntimeError, IndexError) as exc:
            raise ValueError(str(exc)) from exc

    def __dealloc__(self):
        if self._impl != NULL:
            del self._impl

    @property
    def unmerged(self):
        """Whether the grid is the union form (rings never merged)."""
        return bool(self._impl.union_form())


cdef extern from "hier/lift_clip.hpp" namespace "davinci::hier":
    cdef cppclass CLiftAnswer "davinci::hier::LiftAnswer":
        CRingStream and_rings
        CRingStream not_rings
        vector[int64_t] and_cell
        vector[int64_t] not_cell

    void c_lift_clip "davinci::hier::lift_clip"(
        const CHierarchyView& h, const CRowsView& subject, const CRowsView& intruder,
        int64_t top, cppbool want_and, cppbool want_not, uint32_t layer_key, int threads,
        CSharedPlacements placements, CLiftAnswer& out) except + nogil


def lift_clip(dict hier, dict subject, dict intruder, int64_t top, bint want_and=False,
              bint want_not=True, uint32_t layer_key=0, int threads=0,
              PlacementTable placements=None, bint narrow=False):
    """``and`` / ``not`` of two deep operands answered in the cells (``hier/lift_clip.hpp``).

    Parameters
    ----------
    hier : dict
        As :class:`HierTwoLayer`'s.
    subject, intruder : dict
        The operands' stored rows: ``x``, ``y``, ``sizes``, ``cell``.
    top : int
        The cell whose projection counts.
    want_and, want_not : bool, optional
        Which answers to build.
    layer_key : int, optional
        For the merged sets.
    threads : int, optional
        0 = OpenMP's default.
    placements : PlacementTable, optional
        The layout's shared table.
    narrow : bool, optional
        Answer the coordinates as int32 (an int32 run): each comes back None
        when a value leaves int32.

    Returns
    -------
    tuple
        ``(and, not)``, each ``((x, y, sizes), cell)`` -- int64 rings in the
        store's winding, each in the frame of its cell -- or None when not
        asked.

    Raises
    ------
    ValueError
        For malformed columns and for whatever the index refuses.

    Notes
    -----
    The lift (release 1.2.0's Python ``lift_clip``) in one call: each subject row
    answered against its own subtree, pieces an outside intruder can reach
    lifted. Memory: the index, the contexts, the pieces, the answer.
    """
    cdef list keep = []
    cdef CHierarchyView h = _hierarchy_view(hier, keep)
    cdef CRowsView sv = _rows_view(subject, keep)
    cdef CRowsView iv = _rows_view(intruder, keep)
    cdef CSharedPlacements shared
    if placements is not None:
        shared = placements._impl
        keep.append(placements)
    cdef CLiftAnswer out
    with nogil:
        c_lift_clip(h, sv, iv, top, want_and, want_not, layer_key, threads, shared, out)
    cdef size_t answer_vertices = out.and_rings.x.size() + out.not_rings.x.size()
    # THE ANSWER TAKEN AT THE RUN'S WIDTH (`narrow`: int32), each C++ vector
    # freed as soon as it is copied: it never exists twice at int64
    got_and = got_not = None
    if want_and:
        got_and = ((_take_coords(out.and_rings.x, narrow), _take_coords(out.and_rings.y, narrow),
                    _take64(out.and_rings.sizes)), _take64(out.and_cell))
    if want_not:
        got_not = ((_take_coords(out.not_rings.x, narrow), _take_coords(out.not_rings.y, narrow),
                    _take64(out.not_rings.sizes)), _take64(out.not_cell))
    # THE LIFT'S FREED HEAP GOES BACK: its pieces, contexts and outcomes were
    # small blocks in every thread's arena and its int64 answer was freed as
    # it was copied, all of it kept resident by glibc until trimmed. Only
    # after a large answer: the trim walks every arena of the process.
    if answer_vertices >= (1 << 20):
        malloc_trim(0)
    return got_and, got_not


def _exact_contact_segment_tests():
    """Segment tests the halo map's exact contact has made; FOR TESTS ONLY.

    Returns
    -------
    int
        Since the process began: segment-against-segment tests of the exact
        contact map (``halo_map(..., exact=True)`` at a zero halo). They grow
        with the edges near each contact, not with the product of two
        polygons' sizes.
    """
    return c_exact_contact_segment_tests()


def _ring_stream_teams():
    """Thread teams the ring streams have opened; FOR TESTS ONLY.

    Returns
    -------
    int
        Since the process began: teams opened by the ring stream every
        ``Region.rings()`` is written through (``bridge::ring_stream``) --
        only for a batch whose holes' join work, or whose copy, passes the
        measured line; never for a region of light polygons.
    """
    return ring_stream_team_count()


def halo_map(dict hier, dict rows, int64_t top, int64_t halo, int threads=0,
             PlacementTable placements=None, bint exact=False):
    """The halo map of one hierarchical layer (``hier/halo_map.hpp``).

    Parameters
    ----------
    hier : dict
        As :class:`HierTwoLayer`'s.
    rows : dict
        The layer's rows: ``x``, ``y`` (int32 or int64), ``sizes``,
        ``cell`` (int64), every row in an identity frame of its cell.
    top : int
        The cell whose projection counts.
    halo : int
        The distance, dbu (0: boxes that touch).
    threads : int, optional
        0 = OpenMP's default.
    placements : PlacementTable, optional
        The layout's shared table.
    exact : bool, optional
        At a zero halo, pair rows whose closed polygons share a point (an
        exact contact map) instead of rows whose boxes touch.

    Returns
    -------
    tuple or None
        ``(first, second, lattice)``: int64 distinct row pairs (first <
        second, sorted) whose images' boxes come within ``halo`` somewhere
        in the projection, and an int64 ``(k, 3)`` table of distinct ``(p,
        q, cell)`` (p <= q) for the rows an array's own members bring
        within ``halo``, with the cell the array is stated in. None when the
        search gave up (an array too dense to search).

    Raises
    ------
    ValueError
        For malformed columns and for whatever the index refuses (a
        non-orthogonal placement).

    Notes
    -----
    The halo map (``hier/halo_map.hpp``) as sets: the stored pairs and the lattice rows' ``(pid_1,
    pid_2, cell)``, which is all a resolve groups on. Memory: the index, then
    8 B a pair and 24 B a lattice row in the answer.
    """
    cdef list keep = []
    cdef CHierarchyView h = _hierarchy_view(hier, keep)
    cdef CRowsView rv = _rows_view(rows, keep)
    cdef CSharedPlacements shared
    if placements is not None:
        shared = placements._impl
        keep.append(placements)
    cdef vector[int64_t] first
    cdef vector[int64_t] second
    cdef vector[int64_t] lattice
    cdef cppbool ok
    with nogil:
        ok = c_halo_map_columns(h, rv, top, halo, threads, shared, first,
                                second, lattice, exact)
    if not ok:
        return None
    return _copy64(first), _copy64(second), _copy64(lattice).reshape(-1, 3)


cdef class HierMergeAudit:
    """The merge audit of one hierarchical layer (``hier/merge_audit.hpp``).

    Whether every stored row of a layer is, in every placement, one whole
    merged polygon -- an axis-parallel rectangle that touches nothing but
    identical copies of itself. When it is, a per-polygon question is
    answered once per stored row.

    Parameters
    ----------
    hier : dict
        As :class:`HierTwoLayer`'s.
    rows : dict
        The layer's rows: ``x``, ``y`` (int32 or int64), ``sizes``,
        ``cell`` (int64), every row in an identity frame of its cell.
    threads : int, optional
        0 = OpenMP's default.

    Raises
    ------
    ValueError
        For malformed columns and for whatever the index refuses.

    Notes
    -----
    The audit VIEWS the row columns (it keeps their boxes, 32 B a row, and
    4 + 9 B per placement of index); this object holds the arrays for its
    life. Its per-row answers (:meth:`row_boxes`, :meth:`row_kinds`,
    :meth:`row_area2`, :meth:`row_dirty`) are read-only numpy views of its
    own vectors, which keep this object alive -- never copies.
    """

    cdef CMergeAudit* _impl
    cdef list _keep

    def __cinit__(self, dict hier, dict rows, int threads=0, PlacementTable placements=None):
        self._impl = NULL
        self._keep = []
        cdef CHierarchyView h = _hierarchy_view(hier, self._keep)
        cdef CRowsView rv = _rows_view(rows, self._keep)
        cdef CSharedPlacements shared
        if placements is not None:
            shared = placements._impl
            # held, so the layout's weak cache of the table lives while any audit does
            self._keep.append(placements)
        with nogil:
            self._impl = new CMergeAudit(h, rv, threads, shared)

    def __dealloc__(self):
        if self._impl != NULL:
            del self._impl

    @property
    def isolated(self):
        """Whether every stored row is its own merged polygon everywhere."""
        return bool(self._impl.isolated())

    @property
    def refused(self):
        """Whether the search gave up (nothing is proved then)."""
        return bool(self._impl.refused())

    def row_dirty(self):
        """Per row, whether it goes flat.

        Returns
        -------
        numpy.ndarray
            bool per row: in a crossing, neither a rectangle nor a simple
            polygon, or twin-connected to such a row. Every other row is in
            every placement one whole merged polygon touching no flat row.
            A read-only view of the audit's own bytes (no copy).
        """
        cdef const vector[uint8_t]* got = &self._impl.row_dirty()
        return self._column((<vector[uint8_t]*>got).data(), got.size(), 1, 1, b"B",
                            np.uint8).view(bool)

    def polygon_markers(self, rows, bint grid=False, int64_t gx=1, int64_t gy=1,
                        double lo=0, double hi=360, bint negate=False):
        """Select once per stored ring and place its clockwise marker pairs.

        Parameters
        ----------
        rows : array-like
            Positions of clean positive-area rows.
        grid : bool
            Test vertices against gx/gy; otherwise select interior angles.
        gx, gy : int
            Positive grids, in dbu.
        lo, hi : float
            Half-open interior-angle window, degrees.
        negate : bool
            Select corners outside the window.

        Returns
        -------
        numpy.ndarray
            Distinct sorted pairs, eight int64 coordinates per row.
        """
        rows = np.ascontiguousarray(rows, dtype=np.int64)
        if rows.ndim != 1:
            raise ValueError("hier polygon markers: rows must be one-dimensional")
        cdef list keep = []
        cdef int64_t dummy = 0
        cdef const int64_t* selected = _i64_ptr(rows, keep, &dummy)
        cdef int64_t count = len(rows)
        cdef vector[int64_t] out
        with nogil:
            out = self._impl.polygon_markers(selected, count, grid, gx, gy, lo, hi, negate)
        return _copy64(out).reshape(-1, 8)

    def polygon_vertex_counts(self, rows):
        """Merged vertex counts of the clean stored rings, computed natively.

        Parameters
        ----------
        rows : array-like
            Positions of clean positive-area rows.

        Returns
        -------
        numpy.ndarray
            One normalized vertex count per stored row.
        """
        rows = np.ascontiguousarray(rows, dtype=np.int64)
        if rows.ndim != 1:
            raise ValueError("hier vertex counts: rows must be one-dimensional")
        cdef list keep = []
        cdef int64_t dummy = 0
        cdef const int64_t* selected = _i64_ptr(rows, keep, &dummy)
        cdef int64_t count = len(rows)
        cdef vector[int64_t] out
        with nogil:
            out = self._impl.polygon_vertex_counts(selected, count)
        return _copy64(out)

    def row_boxes(self):
        """Each row's box in its own cell's frame.

        Returns
        -------
        numpy.ndarray
            ``(rows, 4)`` int64: x0, y0, x1, y1; a read-only view of the
            index's boxes (no copy).
        """
        cdef const vector[CHierBox]* boxes = &self._impl.row_boxes()
        # a box is four int64 and nothing else, so the vector is (rows, 4)
        assert sizeof(CHierBox) == 4 * sizeof(int64_t)
        return self._column((<vector[CHierBox]*>boxes).data(), boxes.size(), 4, sizeof(int64_t),
                            b"q", np.int64)

    def row_kinds(self):
        """Per row, what it is.

        Returns
        -------
        numpy.ndarray
            uint8 per row: 1 an axis-parallel rectangle of positive area, 2
            a simple polygon of positive area that is not one, 3 a row of
            zero area (the merged layer does not hold it), 0 anything else.
            A read-only view (no copy).
        """
        cdef const vector[uint8_t]* got = &self._impl.row_kinds()
        return self._column((<vector[uint8_t]*>got).data(), got.size(), 1, 1, b"B", np.uint8)

    def row_area2(self):
        """Per row, twice its area, exact (0 for kinds 0 and 3).

        Returns
        -------
        numpy.ndarray
            int64 per row; a read-only view (no copy).
        """
        cdef const vector[int64_t]* got = &self._impl.row_area2()
        return self._column((<vector[int64_t]*>got).data(), got.size(), 1, sizeof(int64_t), b"q",
                            np.int64)

    cdef object _column(self, const void* data, size_t rows, Py_ssize_t width,
                        Py_ssize_t itemsize, bytes fmt, object dtype):
        # numpy over one of the audit's vectors, held through this object;
        # an empty vector may have no data pointer, so it gets its own array
        if rows == 0:
            return np.empty((0, width), dtype=dtype) if width > 1 else np.empty(0, dtype=dtype)
        return np.asarray(_AuditColumn.over(self, data, <Py_ssize_t>rows, width, itemsize, fmt))

    def axis_classes(self):
        """Per cell, the axis classes its occurrences take.

        Returns
        -------
        numpy.ndarray
            uint8 per cell: bit 0 an occurrence keeps the axes, bit 1 one
            swaps them (an odd quarter turn); 0 for a cell no top reaches.
        """
        cdef const vector[uint8_t]* got = &self._impl.axis_classes()
        out = np.empty(got.size(), dtype=np.uint8)
        cdef uint8_t[::1] view = out
        cdef size_t i
        for i in range(got.size()):
            view[i] = got[0][i]
        return out

    def multiplicity(self):
        """Per cell, how many times it occurs flat (saturating at 2**63 - 1).

        Returns
        -------
        numpy.ndarray
            int64 per cell.
        """
        cdef vector[int64_t] got = self._impl.multiplicity()
        return _copy64(got)

    def placed_rows_touching(self, queries, keep=None, int64_t cap=100000):
        """The placed boxes of the row occurrences touching some query box.

        Parameters
        ----------
        queries : numpy.ndarray
            ``(m, 4)`` int64 boxes x0, y0, x1, y1 in the top cell's frame
            (closed: a shared edge or corner touches).
        keep : numpy.ndarray, optional
            One uint8 per row: only the rows marked count. Every row when
            omitted.
        cap : int, optional
            The budget: the search stops after ``cap + 1`` boxes.

        Returns
        -------
        numpy.ndarray
            ``(k, 4)`` int64 boxes in the top cell's frame; more than
            ``cap`` rows when the budget was exceeded.

        Raises
        ------
        ValueError
            If ``keep`` does not hold one value per row.
        """
        cdef vector[CHierBox] q
        cdef CHierBox b
        cdef vector[CHierBox] found
        cdef const uint8_t* keep_ptr = NULL
        cdef uint8_t[::1] keep_view
        boxes = np.ascontiguousarray(queries, dtype=np.int64).reshape(-1, 4)
        cdef int64_t[:, ::1] qv = boxes
        cdef Py_ssize_t i
        for i in range(qv.shape[0]):
            b.x0 = qv[i, 0]
            b.y0 = qv[i, 1]
            b.x1 = qv[i, 2]
            b.y1 = qv[i, 3]
            q.push_back(b)
        if keep is not None:
            keep_arr = np.ascontiguousarray(keep, dtype=np.uint8)
            if keep_arr.shape[0] != <Py_ssize_t>self._impl.row_boxes().size():
                raise ValueError("placed_rows_touching: one keep value per row")
            if keep_arr.shape[0]:
                keep_view = keep_arr
                keep_ptr = &keep_view[0]
        with nogil:
            found = self._impl.placed_rows_touching(q, keep_ptr, cap)
        out = np.empty((found.size(), 4), dtype=np.int64)
        cdef int64_t[:, ::1] ov = out
        for i in range(<Py_ssize_t>found.size()):
            ov[i, 0] = found[i].x0
            ov[i, 1] = found[i].y0
            ov[i, 2] = found[i].x1
            ov[i, 3] = found[i].y1
        return out

    def image_box(self):
        """The box, in the top's frame, of every placed row.

        Returns
        -------
        tuple or None
            ``(x0, y0, x1, y1)`` int, closed; None when nothing is placed.
        """
        cdef CHierBox b = self._impl.image_box()
        if b.x0 > b.x1 or b.y0 > b.y1:
            return None
        return (b.x0, b.y0, b.x1, b.y1)

    def twin_groups(self):
        """Per row, its twin group (rows drawing one rectangle on one spot).

        Returns
        -------
        numpy.ndarray
            int32 per row, a read-only view (no copy): rows sharing an id
            are twin-connected; a row going flat takes its group along.
        """
        cdef const vector[int32_t]* got = &self._impl.twin_groups()
        return self._column((<vector[int32_t]*>got).data(), got.size(), 1, sizeof(int32_t),
                            b"i", np.int32)

    def relate_images(self, x, y, sizes, keep=None, int threads=0, bint touching=False,
                      bint wound=False, bint unmerged=False):
        """How each row's placed images lie against a merged region.

        Parameters
        ----------
        x, y, sizes : numpy.ndarray
            The region's rings (x and y int32 or int64): a merged region's
            export (outers one way round, holes keyholed), or with ``wound``
            its hulls and holes as rings of their own
            (``Region.hull_and_hole_rings``).
        keep : numpy.ndarray, optional
            One uint8 per row: only the rows marked are asked (the rest
            answer 0). Every row when omitted.
        threads : int, optional
            0 = OpenMP's default (the edge grid's build and the walk).
        touching : bool, optional
            True: an image whose closed box meets the boundary -- a shared
            edge or corner included -- answers 4 (a join's test: such an
            image merges with the region). False: only one the boundary
            passes through (a boolean's test: touching shares no area).
        wound : bool, optional
            The rings are hulls clockwise and holes counter-clockwise, each
            with the region on its right: no keyhole cut, whose landing on
            a sloped edge the export rounds by up to half a dbu, bends an
            edge the images are related to.
        unmerged : bool, optional
            With ``wound``: the rings are any rings -- abutting, overlapping,
            nested, never merged (each placed image of a stored layer) -- and
            the region is their union (``EdgeGrid``'s union form). Exact; an
            edge inside the union where images meet makes the images it
            passes through "cut" (computed by the caller, never decided).
            Refused with ``touching`` (a join's test needs a merged region).

        Returns
        -------
        numpy.ndarray
            uint8 per row, the OR over its images of 1 (an image inside the
            region), 2 (outside: no area shared; with ``touching`` not even
            a point), 4 (cut by its boundary; with ``touching`` also met).

        Raises
        ------
        ValueError
            When the region's rings run both ways round, its edge grid would
            pass its budget, or ``keep`` is not one value per row.

        Notes
        -----
        ``hier/image_relation.hpp``: a subtree no edge of the region enters
        is answered once per cell; elsewhere each image by its box. Memory:
        the region's grid (:class:`ImageRegion`, built for this call and
        released after it) and 1 B per row and per cell a thread.
        """
        if unmerged and (touching or not wound):
            raise ValueError("relate_images: unmerged rings must be wound, with no touching test")
        region = ImageRegion(x, y, sizes, threads=threads, wound=wound, unmerged=unmerged)
        return self.relate_to(region, keep=keep, threads=threads, touching=touching)

    def relate_to(self, ImageRegion region, keep=None, int threads=0, bint touching=False,
                  query_rows=None, query_boxes=None, bint contexts=True):
        """How each row's (or each query box's) placed images lie against a built region.

        Parameters
        ----------
        region : ImageRegion
            The region, binned once (it may serve several calls).
        keep : numpy.ndarray, optional
            One uint8 per row: only the rows marked are asked (the rest
            answer 0). Every row when omitted; ignored with queries.
        threads : int, optional
            0 = OpenMP's default.
        touching : bool, optional
            As :meth:`relate_images`; refused for a union-form region.
        query_rows, query_boxes : numpy.ndarray, optional
            Given together: ask boxes instead of rows -- query ``k`` is the
            box ``query_boxes[k]`` (x0, y0, x1, y1, closed, int64) in the
            cell frame of row ``query_rows[k]``, and must lie inside that
            row's box (a piece of the row). Its images are the row's.
        contexts : bool, optional
            False: every own row (query) of an occurrence is tested image
            by image, never answered from a local key -- for rows too few a
            cell for the key to pay (:func:`_image_contexts`). The answers
            are the same either way.

        Returns
        -------
        numpy.ndarray
            uint8 per row (per query, in the order given), the OR over its
            images of 1 (inside), 2 (outside), 4 (cut), as
            :meth:`relate_images`.

        Raises
        ------
        ValueError
            When ``keep`` is not one value per row, a query names no row or
            its box is not inside the row's, or the walk refuses.

        Notes
        -----
        Pieces of this audit's rows are related on its own index (which
        holds the placements once) instead of an index of their own.
        Memory: 1 B per row (query) and per cell a thread, 8 B a row and 40
        B a query for the query table.
        """
        cdef const uint8_t* keep_ptr = NULL
        cdef uint8_t[::1] keep_view
        cdef vector[uint8_t] got
        cdef CRowQueries queries
        cdef const CRowQueries* queries_ptr = NULL
        cdef Py_ssize_t rows = <Py_ssize_t>self._impl.row_boxes().size()
        if touching and region.unmerged:
            raise ValueError("relate_images: unmerged rings must be wound, with no touching test")
        if (query_rows is None) != (query_boxes is None):
            raise ValueError("relate_to: query_rows and query_boxes go together")
        if query_rows is not None:
            qrows = np.ascontiguousarray(query_rows, dtype=np.int64)
            qboxes = np.ascontiguousarray(query_boxes, dtype=np.int64).reshape(-1, 4)
            if qboxes.shape[0] != qrows.shape[0]:
                raise ValueError("relate_to: one box per query")
            query_off, sorted_boxes, inverse = facade_prepare_queries(qrows, qboxes, self.row_boxes())
            queries.off = _i64p(query_off)
            queries.boxes = _i64p(sorted_boxes)
            queries_ptr = &queries
        elif keep is not None:
            keep_arr = np.ascontiguousarray(keep, dtype=np.uint8)
            if keep_arr.shape[0] != rows:
                raise ValueError("relate_images: one keep value per row")
            if keep_arr.shape[0]:
                keep_view = keep_arr
                keep_ptr = &keep_view[0]
        cdef shared_ptr[const CHierIndex] index
        try:
            with nogil:
                index = self._impl.index()
                got = relate_images(index.get()[0], keep_ptr, region._impl[0], threads,
                                    touching, queries_ptr, contexts)
        except (RuntimeError, IndexError) as exc:
            raise ValueError(str(exc)) from exc
        out = np.empty(got.size(), dtype=np.uint8)
        cdef uint8_t[::1] ov = out
        cdef size_t i
        for i in range(got.size()):
            ov[i] = got[i]
        if queries_ptr != NULL:
            return facade_column(out, rows=inverse)
        return out

    def stats(self):
        """Counts and phase times of the audit.

        Returns
        -------
        dict
            Rows (stored, zero-area, non-rectangles), cells reached, the flat
            row count, pairs searched, ties, lattice offsets, twins,
            crossings, and the index and search times in seconds.
        """
        cdef const CMergeAuditStats* s = &self._impl.stats()
        return {"rows": s.rows, "degenerate_rows": s.degenerate_rows,
                "plain_rows": s.plain_rows, "non_rect_rows": s.non_rect_rows,
                "reached_cells": s.reached_cells, "flat_rows": s.flat_rows,
                "item_pairs": s.item_pairs, "ties": s.ties,
                "lattice_offsets": s.lattice_offsets, "twins": s.twins,
                "crossings": s.crossings, "dirty_rows": s.dirty_rows,
                "dirty_flat_rows": s.dirty_flat_rows, "t_index": s.t_index,
                "t_audit": s.t_audit}

    def release_index(self):
        """Free the placement index the audit searched; the answers stay.

        Returns
        -------
        bool
            True when it was freed; False when it was not built, or a query
            running on another thread still reads it.

        Notes
        -----
        The index holds every placement record of the layout (about 110 B
        a record), the per-row and per-cell answers far less (about 46 B a
        stored row, 9 B a cell). Every view taken from this object stays
        valid: the row boxes are handed over, not copied. A later
        :meth:`placed_rows_touching`, :meth:`relate_images` or
        :meth:`image_box` builds the index again first, from the same
        columns (:meth:`stats` ``t_index`` is what that costs).
        """
        return bool(self._impl.release_index())

    @property
    def index_held(self):
        """Whether the placement index is built now."""
        return bool(self._impl.index_held())

    def index_bytes(self):
        """Bytes the placement index holds now; 0 once released.

        Returns
        -------
        int
            The capacities of the index's own vectors.
        """
        return int(self._impl.index_bytes())


cdef object _copy_held64(const vector[int64_t]* v):
    """A C++ int64 vector the caller still holds, copied into a numpy array."""
    arr = np.empty(v.size(), dtype=np.int64)
    cdef int64_t[::1] view = arr
    cdef size_t i
    for i in range(v.size()):
        view[i] = v[0][i]
    return arr


cdef class HierMerge:
    """The hierarchical read merge of one layer (``hier/hier_merge.hpp``).

    Every cell's own rows merged in the cell's frame, then the merged
    polygons that touch a polygon of another placed instance found per
    cell (never per placement), with repeated constellations searched once;
    the touching pieces resolved into clusters at the lowest cell where
    they meet, each cluster unioned once per cell.

    Parameters
    ----------
    hier : dict
        As :class:`HierTwoLayer`'s.
    rows : dict
        The layer's rows: ``x``, ``y`` (int32 or int64), ``sizes``,
        ``cell`` (int64), every row in an identity frame of its cell.
    layer_key : int
        ``layer << 16 | datatype``, the span merge's key.
    threads : int, optional
        0 = OpenMP's default.
    placements : PlacementTable, optional
        The layout's shared placement table.
    memo_bytes : int, optional
        What the search's memos may hold (bytes); past it they stop growing
        and the search repeats work instead.

    Raises
    ------
    ValueError
        For malformed columns and for whatever the index refuses.

    Notes
    -----
    The row columns are read during construction only. What is held: the
    merged polygons (16 B a vertex, 24 B a ring), one byte a polygon of
    marks, the index over the merged polygons (about 110 B a placement
    record plus 40 B a polygon), about 70 B an item (a merged polygon or an
    image a touch reached) and the clusters' unions (24 B a vertex).
    """

    cdef CHierMerge* _impl
    cdef uint32_t _layer_key

    def __cinit__(self, dict hier, dict rows, uint32_t layer_key, int threads=0,
                  PlacementTable placements=None, int64_t memo_bytes=256 << 20):
        self._impl = NULL
        self._layer_key = layer_key
        keep = []
        cdef CHierarchyView h = _hierarchy_view(hier, keep)
        cdef CRowsView rv = _rows_view(rows, keep)
        cdef CSharedPlacements shared
        if placements is not None:
            shared = placements._impl
        with nogil:
            self._impl = new CHierMerge(h, rv, layer_key, threads, shared, memo_bytes)

    def __dealloc__(self):
        if self._impl != NULL:
            del self._impl

    def stats(self):
        """Counts and phase times of the merge and the search.

        Returns
        -------
        dict
            Stored rows, merged polygons and holes, carrying and reached
            cells, item pairs, constellations searched and skipped by the
            memo, lattice offsets, ties, window descents and memo hits,
            polygon pairs tested and touching, marked polygons; the records
            (paths, pairs, hits, array offsets), the cells of whole content,
            the images made, the clusters unioned and the rings they read,
            the answer's polygons per cell (all cells, the top cells), the
            placed polygons and how many of them a top cell's unions hold;
            the merge, index, search, resolve and union times in seconds.
        """
        cdef const CHierMergeStats* s = &self._impl.stats()
        return {"stored_rows": s.stored_rows, "merged_polygons": s.merged_polygons,
                "merged_holes": s.merged_holes, "carrying_cells": s.carrying_cells,
                "reached_cells": s.reached_cells, "item_pairs": s.item_pairs,
                "constellations": s.constellations, "memo_hits": s.memo_hits,
                "lattice_offsets": s.lattice_offsets,
                "dual_descents": s.dual_descents, "ties": s.ties,
                "window_queries": s.window_queries, "window_hits": s.window_hits,
                "polygon_pairs": s.polygon_pairs, "touching_pairs": s.touching_pairs,
                "marked_polygons": s.marked_polygons,
                "largest_descent": s.largest_descent,
                "memo_constellations": s.memo_constellations,
                "memo_windows": s.memo_windows,
                "memo_window_refs": s.memo_window_refs,
                "memo_bytes_held": s.memo_bytes_held,
                "path_nodes": s.path_nodes, "pair_records": s.pair_records,
                "hit_records": s.hit_records, "lattice_records": s.lattice_records,
                "content_cells": s.content_cells, "image_items": s.image_items,
                "clusters_unioned": s.clusters_unioned, "union_rings": s.union_rings,
                "hier_shapes": s.hier_shapes, "top_shapes": s.top_shapes,
                "placed_polygons": s.placed_polygons, "top_pooled": s.top_pooled,
                "t_merge": s.t_merge, "t_index": s.t_index, "t_search": s.t_search,
                "t_resolve": s.t_resolve, "t_union": s.t_union}

    def merged(self):
        """The per-cell merged polygons.

        Returns
        -------
        dict
            ``hx hy hsizes hcell``: one hull ring per polygon (clockwise)
            and its cell; ``ox oy osizes oowner``: the hole rings
            (counter-clockwise), grouped by polygon, and their polygon.
            int64 copies.
        """
        return {"hx": _copy_held64(&self._impl.hull_x()),
                "hy": _copy_held64(&self._impl.hull_y()),
                "hsizes": _copy_held64(&self._impl.hull_sizes()),
                "hcell": _copy_held64(&self._impl.hull_cell()),
                "ox": _copy_held64(&self._impl.hole_x()),
                "oy": _copy_held64(&self._impl.hole_y()),
                "osizes": _copy_held64(&self._impl.hole_sizes()),
                "oowner": _copy_held64(&self._impl.hole_owner())}

    def marks(self):
        """Per merged polygon, whether it leaves its cell.

        Returns
        -------
        numpy.ndarray
            bool per polygon: it touches or overlaps a polygon of another
            placed instance in some placement.
        """
        cdef vector[uint8_t] got = self._impl.marks()
        out = np.empty(got.size(), dtype=np.uint8)
        cdef uint8_t[::1] view = out
        cdef size_t i
        for i in range(got.size()):
            view[i] = got[i]
        return out.view(bool)

    def flat_view(self, str mode="clusters"):
        """The flat merge's polygons, built from the hierarchy.

        Parameters
        ----------
        mode : str, optional
            ``"clusters"``: every cell occurrence's root clusters and the
            images of its children's leaving clusters (the answer);
            ``"top_pool"``: every polygon that touches nothing placed as it
            stands, the rest merged in one pool (the first stage's view);
            ``"resident"``: every polygon placed and nothing merged -- a
            deliberately wrong answer wherever two instances touch (an
            exactness check's own test).

        Returns
        -------
        tuple of numpy.ndarray
            ``(x, y, sizes)`` int64: per polygon its hull clockwise, then
            its holes counter-clockwise.

        Raises
        ------
        ValueError
            For another mode.
        """
        cdef vector[int64_t] x
        cdef vector[int64_t] y
        cdef vector[int64_t] sizes
        cdef int code
        if mode == "clusters":
            code = 0
        elif mode == "resident":
            code = 1
        elif mode == "top_pool":
            code = 2
        else:
            raise ValueError(f"flat_view: unknown mode {mode!r}")
        with nogil:
            self._impl.flat_view(x, y, sizes, <CFlatViewMode>code)
        ox = _copy64(x)
        vector[int64_t]().swap(x)
        oy = _copy64(y)
        vector[int64_t]().swap(y)
        return ox, oy, _copy64(sizes)

    def region(self):
        """The ``"clusters"`` view held as a MERGED region, with no ring stream between.

        Returns
        -------
        Region
            The flat merge's polygons -- but for a crossing of two
            placements' sloped edges between grid points, rounded in the
            frame of the cell where they meet, up to 1 dbu from the flat
            merge's (KLayout's deep merge rounds it there too) -- one path
            a ring, each hole owned by the hull it was written after, the
            islands' parents found by containment, no union run over them
            (the clusters were unioned per cell).
        """
        cdef unique_ptr[CPolygonSet] ptr
        with nogil:
            ptr = self._impl.flat_region()
        return Region.wrap(move(ptr), self._layer_key)


cdef extern from "bridge/strange.hpp" namespace "davinci::bridge":
    cdef cppclass CStrangePolygons "davinci::bridge::StrangePolygons":
        CRingStream rings
        vector[int64_t] variants
    CStrangePolygons c_strange_polygon_check "davinci::bridge::strange_polygon_check"(
        const int64_t* x, const int64_t* y, const int64_t* sizes,
        size_t count, const int64_t* variants) except + nogil
    vector[uint64_t] c_strange_polygon_stats "davinci::bridge::strange_polygon_stats"(
        cppbool reset) except +


def strange_polygon_check(x, y, sizes, variants=None):
    """Raw per-polygon winding markers, calculated entirely in C++.

    Returns
    -------
    tuple
        Marker x, y, sizes and inherited cell variants (int64 columns).
    """
    xs, ys, ss = _stream(x, y, sizes)
    vs = np.zeros(ss.shape[0], dtype=np.int64) if variants is None else np.ascontiguousarray(variants, dtype=np.int64)
    if vs.ndim != 1 or vs.shape[0] != ss.shape[0]:
        raise ValueError("strange_polygon_check: one variant per source polygon")
    cdef const int64_t[::1] vx = np.ascontiguousarray(xs, dtype=np.int64)
    cdef const int64_t[::1] vy = np.ascontiguousarray(ys, dtype=np.int64)
    cdef const int64_t[::1] sz = ss
    cdef const int64_t[::1] ct = vs
    cdef int64_t dummy = 0
    cdef const int64_t* px = &vx[0] if vx.shape[0] else &dummy
    cdef const int64_t* py = &vy[0] if vy.shape[0] else &dummy
    cdef const int64_t* ps = &sz[0] if sz.shape[0] else &dummy
    cdef const int64_t* pc = &ct[0] if ct.shape[0] else &dummy
    cdef CStrangePolygons answer
    with nogil:
        answer = c_strange_polygon_check(px, py, ps, sz.shape[0], pc)
    return (_copy64(answer.rings.x), _copy64(answer.rings.y),
            _copy64(answer.rings.sizes), _copy64(answer.variants))


def strange_polygon_stats(bint reset=False):
    """Native source-polygon counts since the last reset.

    Returns
    -------
    dict
        Counts of quick-rejected, swept and flagged source polygons.
    """
    cdef vector[uint64_t] counts = c_strange_polygon_stats(reset)
    return {"quick_rejected": counts[0], "swept": counts[1], "flagged": counts[2]}


cdef extern from "checks/rect_filter.hpp" namespace "davinci::checks":
    cdef cppclass CRectColumns "davinci::checks::RectColumns":
        const int64_t* x1
        const int64_t* y1
        const int64_t* x2
        const int64_t* y2
    vector[uint8_t] c_rect_keep "davinci::checks::rect_keep_columns" (
        CRectColumns first, int64_t markers, CRectColumns wide, int64_t edges,
        const int64_t* owner, const int64_t* layer, unsigned int modes,
        const int64_t* rows, const int64_t* edge_frames,
        const int64_t* marker_frames) except + nogil


cdef CRectColumns _rect_columns(object columns, int64_t n, list keep) except *:
    cdef CRectColumns c
    cols = [np.ascontiguousarray(v, dtype=np.int64) for v in columns]
    if len(cols) != 4 or any(v.ndim != 1 or len(v) != n for v in cols):
        raise ValueError("rectangle filter: four equal length columns required")
    keep.extend(cols)
    c.x1, c.y1, c.x2, c.y2 = _i64p(cols[0]), _i64p(cols[1]), _i64p(cols[2]), _i64p(cols[3])
    return c


def rect_filter_keep(first, wide, owner, layer, unsigned int modes,
                     rows=None, edge_frames=None, marker_frames=None):
    """Filter borrowed scanner columns natively, with storage per marker.

    Parameters
    ----------
    first, wide : tuple
        Four host coordinate columns of markers and scanner edges.
    owner, layer : array-like
        Polygon identity and layer per scanner edge.
    modes : int
        Bitset in public rectangle mode order.
    rows, edge_frames, marker_frames : array-like, optional
        Source rows for whole edges, or frame keys for rounded pieces.

    Returns
    -------
    numpy.ndarray
        Boolean keep mask, one value per marker.
    """
    if owner is None or layer is None:
        raise ValueError("rectangle filter: owner and layer columns required")
    cdef int64_t n = len(first[0]), e = len(wide[0])
    cdef list keep = []
    cdef CRectColumns f = _rect_columns(first, n, keep)
    cdef CRectColumns w = _rect_columns(wide, e, keep)
    cdef const int64_t* ptrs[5]
    cdef int k
    cdef vector[uint8_t] answer
    cdef uint8_t[::1] view
    for k, (col, count) in enumerate(((owner, e), (layer, e), (rows, n),
                                     (edge_frames, e), (marker_frames, n))):
        ptrs[k] = NULL
        if col is not None:
            a = np.ascontiguousarray(col, dtype=np.int64)
            if a.ndim != 1 or len(a) != count:
                raise ValueError("rectangle filter: metadata length mismatch")
            keep.append(a)
            ptrs[k] = _i64p(a)
    with nogil:
        answer = c_rect_keep(f, n, w, e, ptrs[0], ptrs[1], modes, ptrs[2], ptrs[3], ptrs[4])
    out = np.empty(n, dtype=np.uint8)
    view = out
    if n:
        memcpy(&view[0], answer.data(), n)
    return out.view(np.bool_)


cdef object _frame_coordinate_width(object source, object dtype):
    # Range-check narrowed coordinates in a native loop; matching width is a
    # view. O(vertices), one output column only when the run is int32.
    if source.dtype == dtype:
        return source
    cdef const int64_t[::1] values = source
    cdef int32_t[::1] target
    cdef Py_ssize_t k
    out = np.empty(len(source), dtype=dtype)
    target = out
    for k in range(values.shape[0]):
        if values[k] < -2147483648 or values[k] > 2147483647:
            raise OverflowError("frame sizing: coordinate exceeds run width")
        target[k] = <int32_t>values[k]
    return out


def frame_run_width(stream, dtype):
    """Restore the run width at a native sizing handoff.

    Parameters
    ----------
    stream : tuple
        Int64 x/y and sizes returned by the flat kernel.
    dtype : numpy.dtype
        Original int32 or int64 coordinate width.

    Returns
    -------
    tuple
        Checked coordinates at the run width and unchanged sizes.
    """
    return (_frame_coordinate_width(stream[0], dtype),
            _frame_coordinate_width(stream[1], dtype), stream[2])


def sized_frame_patch(uint32_t layer_key, x, y, sizes, int64_t dx, int64_t dy,
                      int mode, uint32_t top_variant):
    """Size a locally projected patch with the existing flat kernel.

    Parameters
    ----------
    layer_key, x, y, sizes, dx, dy, mode
        Region.from_rings / Region.sized arguments, at the source width.
    top_variant : int
        Identity variant of the top, for every generated output ring.

    Returns
    -------
    tuple
        (x, y, sizes) and uint32 attribution. Geometry work is C++;
        conversion to the original coordinate width happens only here.
    """
    region = Region.from_rings(layer_key, x, y, sizes)
    answer, refusal = region.sized(dx, dy, mode)
    if answer is None:
        raise NotImplementedError(f"local frame sizing: flat kernel refusal {refusal}")
    ox, oy, os = answer.rings()
    owners = np.empty(os.shape[0], dtype=np.uint32)
    cdef uint32_t[::1] attribution = owners
    cdef Py_ssize_t k
    for k in range(attribution.shape[0]):
        attribution[k] = top_variant
    return frame_run_width((ox, oy, os), x.dtype), owners


cdef extern from "hier/regular_frames.hpp" namespace "davinci::hier":
    void c_regular_frames "davinci::hier::resolve_regular_frames"(
        const CResolvePlan64&, const CResolveRows64&, uint64_t,
        const int64_t*, const int64_t*, int64_t, const double*, const double*,
        const uint8_t*, int64_t, int, CResolveAnswer64&) except + nogil


def regular_frame_operand(dict plan, x, y, starts, sizes, owner, int64_t halo):
    """Resolve the safe sizing remainder after pruning empty bent branches.

    Parameters
    ----------
    plan : dict
        Host placement plan; engine columns only cross this interface.
    x, y, starts, sizes, owner
        Contiguous source-row columns, with variant attribution.
    halo : int
        Sizing interaction halo in database units.

    Returns
    -------
    tuple
        Native resolved x, y, sizes and frames, at the original width.
    """
    cdef list keep = []
    cdef int64_t d64 = 0
    cdef uint8_t d8 = 0
    cdef CResolvePlan64 p
    p.n_cells = int(plan["n_cells"])
    p.top = int(plan["top"])
    p.level = _i64_ptr(plan["level"], keep, &d64)
    p.e_parent = _i64_ptr(plan["e_parent"], keep, &d64)
    p.e_child = _i64_ptr(plan["e_child"], keep, &d64)
    p.n_edges = len(plan["e_parent"])
    p.n_single = len(plan["s_parent"])
    p.s_parent = _i64_ptr(plan["s_parent"], keep, &d64)
    p.s_ref_cell = _i64_ptr(plan["s_ref_cell"], keep, &d64)
    p.s_ref_ct = _i64_ptr(plan["s_ref_ct"], keep, &d64)
    p.s_dx = _i64_ptr(plan["s_dx"], keep, &d64)
    p.s_dy = _i64_ptr(plan["s_dy"], keep, &d64)
    p.n_array = len(plan["a_parent"])
    p.a_parent = _i64_ptr(plan["a_parent"], keep, &d64)
    p.a_ref_cell = _i64_ptr(plan["a_ref_cell"], keep, &d64)
    p.a_ref_ct = _i64_ptr(plan["a_ref_ct"], keep, &d64)
    p.a_x = _i64_ptr(plan["a_x"], keep, &d64)
    p.a_y = _i64_ptr(plan["a_y"], keep, &d64)
    p.a_cols = _i64_ptr(plan["a_cols"], keep, &d64)
    p.a_rows = _i64_ptr(plan["a_rows"], keep, &d64)
    p.a_csx = _i64_ptr(plan["a_csx"], keep, &d64)
    p.a_csy = _i64_ptr(plan["a_csy"], keep, &d64)
    p.a_rsx = _i64_ptr(plan["a_rsx"], keep, &d64)
    p.a_rsy = _i64_ptr(plan["a_rsy"], keep, &d64)
    cdef CResolveRows64 rows
    rows.n = len(sizes)
    rows.x = _i64_ptr(x, keep, &d64)
    rows.y = _i64_ptr(y, keep, &d64)
    rows.starts = _i64_ptr(starts, keep, &d64)
    rows.sizes = _i64_ptr(sizes, keep, &d64)
    cdef const int64_t* owners = _i64_ptr(owner, keep, &d64)
    cdef const int64_t* cells = _i64_ptr(plan["cell_of"], keep, &d64)
    cdef const uint8_t* mirrors = _u8_ptr(plan["ct_mirror"], keep, &d8)
    cdef const double[::1] angles = np.ascontiguousarray(plan["ct_angle"], dtype=np.float64)
    cdef const double[::1] magnifications = np.ascontiguousarray(plan["ct_mag"], dtype=np.float64)
    cdef CResolveAnswer64 out
    cdef int64_t variants = angles.shape[0]
    cdef uint64_t vertices = len(x)
    if len(y) != vertices or len(owner) != rows.n or len(starts) != rows.n:
        raise ValueError("regular sizing: unequal column lengths")
    if len(plan["cell_of"]) != variants or magnifications.shape[0] != variants or len(plan["ct_mirror"]) != variants:
        raise ValueError("regular sizing: unequal variant column lengths")
    with nogil:
        c_regular_frames(p, rows, vertices, owners, cells, variants,
                          &angles[0], &magnifications[0], mirrors, halo, 1, out)
    stream = frame_run_width((_copy64(out.x), _copy64(out.y), _copy64(out.sizes)), x.dtype)
    return (*stream, _copy64(out.frame))


cdef extern from "hier/regular_frames.hpp" namespace "davinci::hier":
    cdef cppclass CRegularSelection "davinci::hier::RegularSelection":
        bint regular
        vector[int64_t] singles, arrays, parent, child
        vector[uint8_t] quarter, mirrors, used
        vector[double] angles, magnifications
    vector[int64_t] c_retained_column "davinci::hier::retained_column"(
        const int64_t*, const vector[int64_t]&) except +
    CRegularSelection c_retained_regular "davinci::hier::retained_regular_plan"(
        const CResolvePlan64&, const int64_t*, int64_t, const int64_t*, int64_t,
        const int64_t*, int64_t, const double*, const double*, const uint8_t*) except + nogil


def retained_plan(dict plan, first, second=None):
    """Pruned plan columns and regularity, decided in C++ before indexing.

    Parameters
    ----------
    plan : dict
        Checked host placement columns.
    first, second : array
        Variant attribution of the two operands; second may be absent.

    Returns
    -------
    dict
        Host plan with only retained placements and a regularity scalar.
    """
    cdef list keep = []
    cdef int64_t d64 = 0
    cdef uint8_t d8 = 0
    cdef CResolvePlan64 p
    p.n_cells = int(plan["n_cells"])
    p.top = int(plan["top"])
    p.level = _i64_ptr(plan["level"], keep, &d64)
    p.e_parent = _i64_ptr(plan["e_parent"], keep, &d64)
    p.e_child = _i64_ptr(plan["e_child"], keep, &d64)
    p.n_edges = len(plan["e_parent"])
    p.n_single = len(plan["s_parent"])
    p.s_parent = _i64_ptr(plan["s_parent"], keep, &d64)
    p.s_ref_cell = _i64_ptr(plan["s_ref_cell"], keep, &d64)
    p.s_ref_ct = _i64_ptr(plan["s_ref_ct"], keep, &d64)
    p.s_dx = _i64_ptr(plan["s_dx"], keep, &d64)
    p.s_dy = _i64_ptr(plan["s_dy"], keep, &d64)
    p.n_array = len(plan["a_parent"])
    p.a_parent = _i64_ptr(plan["a_parent"], keep, &d64)
    p.a_ref_cell = _i64_ptr(plan["a_ref_cell"], keep, &d64)
    p.a_ref_ct = _i64_ptr(plan["a_ref_ct"], keep, &d64)
    p.a_x = _i64_ptr(plan["a_x"], keep, &d64)
    p.a_y = _i64_ptr(plan["a_y"], keep, &d64)
    p.a_cols = _i64_ptr(plan["a_cols"], keep, &d64)
    p.a_rows = _i64_ptr(plan["a_rows"], keep, &d64)
    p.a_csx = _i64_ptr(plan["a_csx"], keep, &d64)
    p.a_csy = _i64_ptr(plan["a_csy"], keep, &d64)
    p.a_rsx = _i64_ptr(plan["a_rsx"], keep, &d64)
    p.a_rsy = _i64_ptr(plan["a_rsy"], keep, &d64)
    cdef int64_t na = len(first), nb = 0 if second is None else len(second)
    cdef const int64_t* a = _i64_ptr(first, keep, &d64)
    cdef const int64_t* b = <const int64_t*>&d64 if second is None else _i64_ptr(second, keep, &d64)
    cdef const int64_t* cells = _i64_ptr(plan["cell_of"], keep, &d64)
    cdef const uint8_t* mirrors = _u8_ptr(plan["ct_mirror"], keep, &d8)
    cdef const double[::1] angles = np.ascontiguousarray(plan["ct_angle"], dtype=np.float64)
    cdef const double[::1] mags = np.ascontiguousarray(plan["ct_mag"], dtype=np.float64)
    cdef int64_t variants = len(plan["cell_of"])
    cdef CRegularSelection selected
    if angles.shape[0] != variants or mags.shape[0] != variants or len(plan["ct_mirror"]) != variants:
        raise ValueError("retained plan: unequal variant column lengths")
    with nogil:
        selected = c_retained_regular(p, a, na, b, nb, cells, variants,
                                      &angles[0], &mags[0], mirrors)
    answer = dict(plan)
    for key in ("s_parent", "s_ref_cell", "s_ref_ct", "s_parent_ct", "s_dx", "s_dy"):
        answer[key] = _retained_column(plan[key], selected.singles)
    for key in ("a_parent", "a_ref_cell", "a_ref_ct", "a_parent_ct", "a_x", "a_y",
                "a_cols", "a_rows", "a_csx", "a_csy", "a_rsx", "a_rsy"):
        answer[key] = _retained_column(plan[key], selected.arrays)
    answer["e_parent"], answer["e_child"] = _copy64(selected.parent), _copy64(selected.child)
    answer["vq"], answer["vm"] = _copy8(selected.quarter), _copy8(selected.mirrors)
    answer["ct_angle"] = _copy_double(selected.angles)
    answer["ct_mag"] = _copy_double(selected.magnifications)
    answer["ct_mirror"] = _copy8(selected.mirrors).astype(bool)
    answer["_regular"] = bool(selected.regular)
    return answer


cdef object _copy8(const vector[uint8_t]& values):
    # Copy a native byte column exactly once at the interface, O(values).
    out = np.empty(values.size(), dtype=np.uint8)
    cdef uint8_t[::1] view = out
    if values.size():
        memcpy(&view[0], values.data(), values.size())
    return out


cdef extern from "hier/distance_frames.hpp" namespace "davinci::hier":
    cdef cppclass CFrameCheckRows "davinci::hier::FrameCheckRows":
        const int64_t *x, *y, *starts, *sizes, *owners
        int64_t rows, vertices
    vector[int64_t] c_regular_check "davinci::hier::regular_check_pairs"(
        const CResolvePlan64&, const CFrameCheckRows&, const CFrameCheckRows&,
        const int64_t*, int64_t, const double*, const double*, const uint8_t*,
        uint32_t, int64_t, const CCheckOptions&, bint, uint64_t) except + nogil
    void c_retained_halo "davinci::hier::retained_halo_pairs"(
        const CResolvePlan64&, const CFrameCheckRows&, const int64_t*, int64_t,
        int64_t, bint, vector[int64_t]&, vector[int64_t]&, vector[int64_t]&) except + nogil
    vector[int64_t] c_join_frame_pairs "davinci::hier::join_frame_pairs"(
        const int64_t*, int64_t, const int64_t*, int64_t, bint, uint64_t) except + nogil


cdef CFrameCheckRows _frame_check_rows(object columns, list keep, int64_t* dummy) except *:
    # Marshal five checked source columns, retaining widened buffers for call.
    cdef CFrameCheckRows out
    x, y, starts, sizes, owners = columns
    out.x = _i64_ptr(x, keep, dummy)
    out.y = _i64_ptr(y, keep, dummy)
    out.starts = _i64_ptr(starts, keep, dummy)
    out.sizes = _i64_ptr(sizes, keep, dummy)
    out.owners = _i64_ptr(owners, keep, dummy)
    out.rows, out.vertices = len(sizes), len(x)
    if len(y) != out.vertices or len(starts) != out.rows or len(owners) != out.rows:
        raise ValueError("regular check: unequal column lengths")
    return out


def regular_distance(dict plan, first, second, options, uint32_t key, int64_t halo):
    """Measure regular rows per resolving frame with the C++ flat kernel.

    Parameters
    ----------
    plan, first, second, options, key, halo
        Pruned host plan, source columns, parsed options, key and safe reach.

    Returns
    -------
    numpy.ndarray
        Eight marker columns, expanded without an image table and deduped.
    """
    from davinci.placement import _memory_box_bytes

    cdef uint64_t budget = _memory_box_bytes()
    incoming = 32 * len(first[0]) + 64 * len(first[3])
    if second is not None:
        incoming += 32 * len(second[0]) + 64 * len(second[3])
    if incoming > budget:
        raise MemoryError("regular check: source columns exceed projection budget")
    cdef list keep = []
    cdef int64_t d64 = 0
    cdef uint8_t d8 = 0
    cdef CResolvePlan64 p
    p.n_cells = int(plan["n_cells"])
    p.top = int(plan["top"])
    p.level = _i64_ptr(plan["level"], keep, &d64)
    p.e_parent = _i64_ptr(plan["e_parent"], keep, &d64)
    p.e_child = _i64_ptr(plan["e_child"], keep, &d64)
    p.n_edges = len(plan["e_parent"])
    p.n_single = len(plan["s_parent"])
    p.s_parent = _i64_ptr(plan["s_parent"], keep, &d64)
    p.s_ref_cell = _i64_ptr(plan["s_ref_cell"], keep, &d64)
    p.s_ref_ct = _i64_ptr(plan["s_ref_ct"], keep, &d64)
    p.s_dx = _i64_ptr(plan["s_dx"], keep, &d64)
    p.s_dy = _i64_ptr(plan["s_dy"], keep, &d64)
    p.n_array = len(plan["a_parent"])
    p.a_parent = _i64_ptr(plan["a_parent"], keep, &d64)
    p.a_ref_cell = _i64_ptr(plan["a_ref_cell"], keep, &d64)
    p.a_ref_ct = _i64_ptr(plan["a_ref_ct"], keep, &d64)
    p.a_x = _i64_ptr(plan["a_x"], keep, &d64)
    p.a_y = _i64_ptr(plan["a_y"], keep, &d64)
    p.a_cols = _i64_ptr(plan["a_cols"], keep, &d64)
    p.a_rows = _i64_ptr(plan["a_rows"], keep, &d64)
    p.a_csx = _i64_ptr(plan["a_csx"], keep, &d64)
    p.a_csy = _i64_ptr(plan["a_csy"], keep, &d64)
    p.a_rsx = _i64_ptr(plan["a_rsx"], keep, &d64)
    p.a_rsy = _i64_ptr(plan["a_rsy"], keep, &d64)
    p.vq = _u8_ptr(plan["vq"], keep, &d8)
    p.vm = _u8_ptr(plan["vm"], keep, &d8)
    cdef CFrameCheckRows a = _frame_check_rows(first, keep, &d64)
    if second is None:
        second = tuple(c[:0] for c in first)
    cdef CFrameCheckRows b = _frame_check_rows(second, keep, &d64)
    cdef const int64_t* cells = _i64_ptr(plan["cell_of"], keep, &d64)
    cdef const uint8_t* mirrors = _u8_ptr(plan["ct_mirror"], keep, &d8)
    cdef const double[::1] angles = np.ascontiguousarray(plan["ct_angle"], dtype=np.float64)
    cdef const double[::1] mags = np.ascontiguousarray(plan["ct_mag"], dtype=np.float64)
    cdef int64_t variants = len(plan["cell_of"])
    cdef CCheckOptions opts
    opts.subject_faces = <CFacingSide><int>_FACING[options.subject_faces]
    opts.partner_faces = <CFacingSide><int>_FACING[options.partner_faces]
    opts.pool = _POOLS[options.pool]
    opts.rule_dbu = options.d
    opts.one_dbu = 1.0
    opts.different_polygons = options.different_polygons
    opts.metric = <CMetric><int>_METRICS[options.metric]
    opts.angle_limit_deg = options.angle
    opts.zero_distance = <CZeroDistance><int>_ZERO_DISTANCE[options.zero_distance]
    opts.min_proj_dbu, opts.max_proj_dbu = options.min_projection, options.max_projection
    opts.with_shielding, opts.whole_edges = options.shielded, options.whole_edges
    opts.return_source_ids, opts.different_properties = False, False
    opts.net_match = <CNetMatch><int>_NET_MATCH["any"]
    opts.threads, opts.debug = 1, False
    cdef bint symmetric = options.symmetric
    cdef vector[int64_t] got
    with nogil:
        got = c_regular_check(p, a, b, cells, variants, &angles[0], &mags[0], mirrors,
                              key, halo, opts, symmetric, budget)
    out = _frame_coordinate_width(_copy64(got), first[0].dtype)
    return np.ascontiguousarray(out.reshape(-1, 8).T)


def join_check_pairs(first, second, bint symmetric):
    """Join local and deep answers in C++, removing coincident markers.

    Parameters
    ----------
    first, second : EdgePairArray
        Route answers whose endpoint columns may be host or device tensors.
    symmetric : bool
        Whether exchanging the two edges preserves a marker.

    Returns
    -------
    numpy.ndarray
        Eight deduplicated coordinate columns at the source width.
    """
    from davinci.placement import _host_column, _memory_box_bytes

    cdef uint64_t budget = _memory_box_bytes()
    if (len(first.a_x1) + len(second.a_x1)) * 128 > budget:
        raise MemoryError("check join: input copies exceed projection budget")
    names = ("a_x1", "a_y1", "a_x2", "a_y2", "b_x1", "b_y1", "b_x2", "b_y2")
    a = np.ascontiguousarray([_host_column(getattr(first, k)) for k in names], dtype=np.int64)
    b = np.ascontiguousarray([_host_column(getattr(second, k)) for k in names], dtype=np.int64)
    cdef const int64_t[:, ::1] va = a, vb = b
    cdef int64_t dummy = 0
    cdef const int64_t* pa = &va[0, 0] if va.shape[1] else &dummy
    cdef const int64_t* pb = &vb[0, 0] if vb.shape[1] else &dummy
    cdef int64_t na = va.shape[1], nb = vb.shape[1]
    cdef vector[int64_t] out
    with nogil:
        out = c_join_frame_pairs(pa, na, pb, nb, symmetric, budget)
    narrowed = _frame_coordinate_width(_copy64(out), _host_column(first.a_x1).dtype)
    return np.ascontiguousarray(narrowed.reshape(-1, 8).T)


def retained_halo(dict plan, x, y, starts, sizes, owner, int64_t halo, bint exact):
    """The halo columns for a C++-pruned regular operand plan.

    Parameters
    ----------
    plan, x, y, starts, sizes, owner, halo, exact
        Checked plan, contiguous attributed rows, reach and contact mode.

    Returns
    -------
    tuple
        First/second stored row pairs and lattice (row, row, cell) columns.
    """
    cdef list keep = []
    cdef int64_t d64 = 0
    cdef uint8_t d8 = 0
    cdef CResolvePlan64 p
    p.n_cells = int(plan["n_cells"])
    p.top = int(plan["top"])
    p.level = _i64_ptr(plan["level"], keep, &d64)
    p.e_parent = _i64_ptr(plan["e_parent"], keep, &d64)
    p.e_child = _i64_ptr(plan["e_child"], keep, &d64)
    p.n_edges = len(plan["e_parent"])
    p.n_single = len(plan["s_parent"])
    p.s_parent = _i64_ptr(plan["s_parent"], keep, &d64)
    p.s_ref_cell = _i64_ptr(plan["s_ref_cell"], keep, &d64)
    p.s_ref_ct = _i64_ptr(plan["s_ref_ct"], keep, &d64)
    p.s_dx = _i64_ptr(plan["s_dx"], keep, &d64)
    p.s_dy = _i64_ptr(plan["s_dy"], keep, &d64)
    p.n_array = len(plan["a_parent"])
    p.a_parent = _i64_ptr(plan["a_parent"], keep, &d64)
    p.a_ref_cell = _i64_ptr(plan["a_ref_cell"], keep, &d64)
    p.a_ref_ct = _i64_ptr(plan["a_ref_ct"], keep, &d64)
    p.a_x = _i64_ptr(plan["a_x"], keep, &d64)
    p.a_y = _i64_ptr(plan["a_y"], keep, &d64)
    p.a_cols = _i64_ptr(plan["a_cols"], keep, &d64)
    p.a_rows = _i64_ptr(plan["a_rows"], keep, &d64)
    p.a_csx = _i64_ptr(plan["a_csx"], keep, &d64)
    p.a_csy = _i64_ptr(plan["a_csy"], keep, &d64)
    p.a_rsx = _i64_ptr(plan["a_rsx"], keep, &d64)
    p.a_rsy = _i64_ptr(plan["a_rsy"], keep, &d64)
    p.vq = _u8_ptr(plan["vq"], keep, &d8)
    p.vm = _u8_ptr(plan["vm"], keep, &d8)
    cdef CFrameCheckRows rows = _frame_check_rows((x, y, starts, sizes, owner), keep, &d64)
    cdef const int64_t* cells = _i64_ptr(plan["cell_of"], keep, &d64)
    cdef int64_t variants = len(plan["cell_of"])
    cdef vector[int64_t] first, second, lattice
    with nogil:
        c_retained_halo(p, rows, cells, variants, halo, exact, first, second, lattice)
    return _copy64(first), _copy64(second), _copy64(lattice).reshape(-1, 3)


cdef object _retained_column(object source, const vector[int64_t]& ids):
    # Column marshalling only; C++ gathers retained placement rows.
    cdef list keep = []
    cdef int64_t dummy = 0
    cdef const int64_t* data = _i64_ptr(source, keep, &dummy)
    cdef vector[int64_t] got = c_retained_column(data, ids)
    return _copy64(got).astype(source.dtype, copy=False)


cdef object _copy_double(const vector[double]& values):
    # Copy a native float column once at the interface, O(values).
    out = np.empty(values.size(), dtype=np.float64)
    cdef double[::1] view = out
    if values.size():
        memcpy(&view[0], values.data(), values.size() * sizeof(double))
    return out


include "_native_payloads.pxi"
include "_port_p1.pxi"
include "_port_p2.pxi"
include "_port_p3.pxi"
include "_port_p4.pxi"
include "_port_p5.pxi"
include "_port_p6.pxi"
include "_port_p7.pxi"
include "_port_p8.pxi"
