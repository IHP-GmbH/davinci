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

#include "geometry/polygon_healer_detail.hpp"

namespace davinci::geometry {

    void PolygonHealer::add_tile_result(PolygonProcessResult& result, int thread_id) {
        FILE* fp = m_thread_files[thread_id];
        auto& index_map = m_thread_indices[thread_id];
        auto& source_map_by_layer = m_thread_source_paths_by_layer[thread_id];
        
        auto& source_props_map_by_layer = m_thread_source_properties_by_layer[thread_id];

        for (const auto& layer : result.fractured_layers) {
            auto& dst_sources = source_map_by_layer[layer.layer_key];
            auto& dst_source_props = source_props_map_by_layer[layer.layer_key];
            std::vector<uint64_t> source_hashes(layer.source_paths.size(), 0);
            std::vector<uint8_t> source_hash_valid(layer.source_paths.size(), 0);
            auto& indices = index_map[layer.layer_key];
            for (size_t path_idx = 0; path_idx < layer.paths.size(); ++path_idx) {
                const auto& path = layer.paths[path_idx];
                if (path.empty()) continue;
                FragmentIndex idx;
                idx.file_offset = ftell(fp);
                idx.point_count = static_cast<uint32_t>(path.size());
                idx.min_x = std::numeric_limits<int64_t>::max();
                idx.min_y = std::numeric_limits<int64_t>::max();
                idx.max_x = std::numeric_limits<int64_t>::min();
                idx.max_y = std::numeric_limits<int64_t>::min();
                if (!layer.source_path_idx.empty() &&
                    path_idx < layer.source_path_idx.size() &&
                    layer.source_path_idx[path_idx] >= 0) {
                    const size_t local_source_idx = static_cast<size_t>(layer.source_path_idx[path_idx]);
                    if (local_source_idx < source_hashes.size()) {
                        // A fractured layer can carry the source table for every
                        // polygon processed by its tile even though only a small
                        // seam-crossing subset emitted fragments. Preserve and
                        // hash a source contour only when a fragment references
                        // it; retaining the whole table dominated contact/via
                        // extraction memory on large box arrays.
                        if (source_hash_valid[local_source_idx] == 0) {
                            const uint64_t h = hash_path64(layer.source_paths[local_source_idx]);
                            source_hashes[local_source_idx] = h;
                            source_hash_valid[local_source_idx] = 1;
                            dst_sources.try_emplace(h, layer.source_paths[local_source_idx]);
                        }
                        idx.source_path_hash = source_hashes[local_source_idx];
                        idx.has_source_path = true;

                        // Associate optional properties with the referenced
                        // source. Multiple fragments can share it; retain the
                        // first property set just as before.
                        if (path_idx < layer.path_property_set_idx.size()) {
                            const int32_t prop_idx = layer.path_property_set_idx[path_idx];
                            if (prop_idx >= 0 &&
                                static_cast<size_t>(prop_idx) < layer.property_sets.size()) {
                                dst_source_props.try_emplace(
                                    idx.source_path_hash,
                                    layer.property_sets[static_cast<size_t>(prop_idx)]
                                );
                            }
                        }
                    }
                }

                for (const auto& pt : path) {
                    int64_t px = pt.x;
                    int64_t py = pt.y;
                    if (px < idx.min_x) idx.min_x = px;
                    if (py < idx.min_y) idx.min_y = py;
                    if (px > idx.max_x) idx.max_x = px;
                    if (py > idx.max_y) idx.max_y = py;
                }
                const size_t wrote = fwrite(
                    path.data(),
                    sizeof(Clipper2Lib::Point64),
                    path.size(),
                    fp
                );
                if (wrote != path.size()) {
                    throw std::runtime_error("PolygonHealer: failed writing fractured path buffer");
                }
                indices.push_back(idx);
            }
        }
        result.fractured_layers.clear();
    }

    std::vector<LayerPolygons> PolygonHealer::heal() {
        const char* mem_debug_raw = std::getenv("DAVINCI_MEM_DEBUG");
        const bool mem_debug = mem_debug_raw && mem_debug_raw[0] != '\0' &&
                               std::strcmp(mem_debug_raw, "0") != 0;
        if (mem_debug) {
            size_t fragment_count = 0;
            size_t fragment_capacity = 0;
            size_t source_count = 0;
            size_t source_points = 0;
            size_t source_point_capacity = 0;
            size_t source_bucket_count = 0;
            for (const auto& thread_map : m_thread_indices) {
                for (const auto& [layer_key, indices] : thread_map) {
                    (void)layer_key;
                    fragment_count += indices.size();
                    fragment_capacity += indices.capacity();
                }
            }
            for (const auto& thread_map : m_thread_source_paths_by_layer) {
                for (const auto& [layer_key, paths] : thread_map) {
                    (void)layer_key;
                    source_count += paths.size();
                    source_bucket_count += paths.bucket_count();
                    for (const auto& [hash, path] : paths) {
                        (void)hash;
                        source_points += path.size();
                        source_point_capacity += path.capacity();
                    }
                }
            }
            std::cout << "[MEM-DEBUG][healer] fragments=" << fragment_count
                      << " fragment_cap=" << fragment_capacity
                      << " fragment_bytes="
                      << fragment_capacity * sizeof(FragmentIndex)
                      << " fragment_index_size=" << sizeof(FragmentIndex)
                      << " wrapper_size=" << sizeof(FragmentWrapper)
                      << " sources=" << source_count
                      << " source_pts=" << source_points
                      << " source_cap=" << source_point_capacity
                      << " source_point_bytes="
                      << source_point_capacity * sizeof(Clipper2Lib::Point64)
                      << " source_buckets=" << source_bucket_count
                      << std::endl;
        }
        const auto heal_t0 = std::chrono::steady_clock::now();
        auto heal_prev = heal_t0;
        auto heal_stage = [&](const char* name) {
            if (!mem_debug) return;
            const auto now = std::chrono::steady_clock::now();
            std::cout << "[MEM-DEBUG][heal] " << std::left << std::setw(22) << name
                      << " t=" << std::right << std::fixed << std::setprecision(1)
                      << std::chrono::duration<double, std::milli>(now - heal_prev).count()
                      << " ms" << std::endl;
            heal_prev = now;
        };

        std::vector<std::unique_ptr<io::StreamReader>> mmapped_readers;
        std::vector<const uint8_t*> file_ptrs;
        for (size_t i = 0; i < m_thread_files.size(); ++i) {
            if (m_thread_files[i]) {
                fflush(m_thread_files[i]);
                try {
                    mmapped_readers.push_back(std::make_unique<io::StreamReader>(m_file_paths[i]));
                    file_ptrs.push_back(mmapped_readers.back()->data());
                } catch (...) {
                    mmapped_readers.push_back(nullptr);
                    file_ptrs.push_back(nullptr);
                }
            } else {
                file_ptrs.push_back(nullptr);
            }
        }

        std::unordered_map<uint32_t, std::vector<FragmentWrapper>> layer_fragments;
        for (size_t tid = 0; tid < m_thread_indices.size(); ++tid) {
            for (const auto& kv : m_thread_indices[tid]) {
                auto& dest = layer_fragments[kv.first];
                dest.reserve(dest.size() + kv.second.size());
                for (const auto& idx : kv.second) {
                    FragmentWrapper fw;
                    fw.file_id = (int)tid;
                    fw.info = idx;
                    dest.push_back(fw);
                }
            }
        }
        m_thread_indices.clear();
        m_thread_indices.shrink_to_fit();
        heal_stage("fragments_gathered");

        std::vector<uint32_t> layers;
        layers.reserve(layer_fragments.size());
        for (const auto& kv : layer_fragments) {
            layers.push_back(kv.first);
        }
        std::sort(layers.begin(), layers.end());
        

        std::vector<HealingJob> global_jobs;
        std::mutex jobs_mutex;
        std::atomic<size_t> stats_total_fragments{0};

        #pragma omp parallel for schedule(dynamic)
        for (size_t i = 0; i < layers.size(); ++i) {
            uint32_t layer_key = layers[i];
            auto& fragments = layer_fragments[layer_key];
            if (fragments.empty()) continue;
            
            stats_total_fragments += fragments.size();

            UnionFind uf;
            uf.init(fragments.size());

            const size_t PARALLEL_THRESHOLD = 50000;
            
            if (fragments.size() < PARALLEL_THRESHOLD) {
                std::vector<size_t> p_indices(fragments.size());
                std::iota(p_indices.begin(), p_indices.end(), 0);
                std::sort(p_indices.begin(), p_indices.end(), [&](size_t a, size_t b) {
                    return fragments[a].info.min_x < fragments[b].info.min_x;
                });

                for (size_t cur = 0; cur < p_indices.size(); ++cur) {
                    size_t idx1 = p_indices[cur];
                    const auto& f1 = fragments[idx1].info;
                    const int64_t max_x_for_scan =
                        m_seam_grid.enabled && f1.max_x < std::numeric_limits<int64_t>::max()
                            ? f1.max_x + 1
                            : f1.max_x;
                    for (size_t next = cur + 1; next < p_indices.size(); ++next) {
                        size_t idx2 = p_indices[next];
                        const auto& f2 = fragments[idx2].info;
                        if (f2.min_x > max_x_for_scan) break;
                        if (check_overlap(f1, f2, m_seam_grid)) {
                            uf.unite(idx1, idx2);
                        }
                    }
                }
            } else {
                std::vector<OverlapEdge> overlaps;
                parallel_detect_overlaps(fragments, m_seam_grid, overlaps);
                
                for (const auto& edge : overlaps) {
                    uf.unite(edge.u, edge.v);
                }
            }

            std::unordered_map<size_t, std::vector<size_t>> clusters;
            for(size_t k=0; k<fragments.size(); ++k) {
                clusters[uf.find(k)].push_back(k);
            }

            std::vector<HealingJob> local_jobs;
            HealingJob current_batch;
            current_batch.layer_key = layer_key;
            current_batch.is_chunk = false;
            current_batch.is_batch = true;
            size_t current_batch_frags = 0;
            const size_t BATCH_TARGET = 2000;
            const size_t CHUNK_SIZE = 2000;
            const size_t CHUNK_TRIGGER = 8000;

            for(auto& [root, members] : clusters) {
                uint64_t cluster_source_path_hash = 0;
                bool cluster_has_source_path = false;
                if (!members.empty()) {
                    cluster_has_source_path = fragments[members.front()].info.has_source_path;
                    cluster_source_path_hash = fragments[members.front()].info.source_path_hash;
                    if (cluster_has_source_path) {
                        for (size_t idx : members) {
                            if (!fragments[idx].info.has_source_path ||
                                fragments[idx].info.source_path_hash != cluster_source_path_hash) {
                                cluster_has_source_path = false;
                                cluster_source_path_hash = 0;
                                break;
                            }
                        }
                    }
                }

                if (members.size() > CHUNK_TRIGGER) {
                    if(!current_batch.batch_clusters.empty()) {
                        local_jobs.push_back(std::move(current_batch));
                        current_batch = HealingJob{};
                        current_batch.layer_key = layer_key;
                        current_batch.is_chunk = false;
                        current_batch.is_batch = true;
                        current_batch_frags = 0;
                    }

                    for(size_t k=0; k<members.size(); k+=CHUNK_SIZE) {
                        size_t end = std::min(k + CHUNK_SIZE, members.size());
                        HealingJob job;
                        job.layer_key = layer_key;
                        job.is_chunk = true;
                        job.chunk_cluster_id = root;
                        job.is_batch = false;
                        job.source_path_hash = cluster_source_path_hash;
                        job.has_source_path = cluster_has_source_path;
                        job.chunk_indices.insert(job.chunk_indices.end(), members.begin()+k, members.begin()+end);
                        local_jobs.push_back(std::move(job));
                    }
                } else if (cluster_has_source_path || members.size() >= BATCH_TARGET) {
                    if(!current_batch.batch_clusters.empty()) {
                        local_jobs.push_back(std::move(current_batch));
                        current_batch = HealingJob{};
                        current_batch.layer_key = layer_key;
                        current_batch.is_chunk = false;
                        current_batch.is_batch = true;
                        current_batch_frags = 0;
                    }

                    HealingJob direct_job;
                    direct_job.layer_key = layer_key;
                    direct_job.is_chunk = false;
                    direct_job.chunk_cluster_id = 0;
                    direct_job.is_batch = true;
                    direct_job.source_path_hash = cluster_source_path_hash;
                    direct_job.has_source_path = cluster_has_source_path;
                    direct_job.batch_clusters.push_back(std::move(members));
                    local_jobs.push_back(std::move(direct_job));
                } else {
                    current_batch.batch_clusters.push_back(std::move(members));
                    current_batch_frags += current_batch.batch_clusters.back().size();
                    if(current_batch_frags >= BATCH_TARGET) {
                        local_jobs.push_back(std::move(current_batch));
                        current_batch = HealingJob{};
                        current_batch.layer_key = layer_key;
                        current_batch.is_chunk = false;
                        current_batch.is_batch = true;
                        current_batch_frags = 0;
                    }
                }
            }
            if(!current_batch.batch_clusters.empty()) {
                local_jobs.push_back(std::move(current_batch));
            }

            std::lock_guard<std::mutex> lock(jobs_mutex);
            global_jobs.insert(global_jobs.end(),
                               std::make_move_iterator(local_jobs.begin()),
                               std::make_move_iterator(local_jobs.end()));
        }


        heal_stage("clusters_and_jobs");

        int max_threads = omp_get_max_threads();
        std::unordered_map<uint32_t, std::unordered_map<uint64_t, Clipper2Lib::Path64>> source_paths_by_layer;
        for (auto& thread_map : m_thread_source_paths_by_layer) {
            for (auto& [layer_key, path_map] : thread_map) {
                auto& dst = source_paths_by_layer[layer_key];
                for (auto& [hash, path] : path_map) {
                    dst.try_emplace(hash, std::move(path));
                }
                path_map.clear();
            }
            thread_map.clear();
        }

        // Merge per-thread source-hash → properties maps into a single map
        // keyed by layer, used below to re-attach properties to healed
        // polygons via their job.source_path_hash.
        std::unordered_map<uint32_t, std::unordered_map<uint64_t, OutputPropertySet>> source_properties_by_layer;
        for (auto& thread_map : m_thread_source_properties_by_layer) {
            for (auto& [layer_key, prop_map] : thread_map) {
                auto& dst = source_properties_by_layer[layer_key];
                for (auto& [hash, prop_set] : prop_map) {
                    dst.try_emplace(hash, std::move(prop_set));
                }
                prop_map.clear();
            }
            thread_map.clear();
        }
        heal_stage("source_maps_merged");

        std::vector<std::unordered_map<uint32_t, LayerPolygons>> thread_results(max_threads);
        std::vector<std::vector<Clipper2Lib::Path64>> chunk_results(global_jobs.size());

        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            std::vector<size_t> tls_indices;
            std::vector<Clipper2Lib::Path64> pool;

            #pragma omp for schedule(dynamic)
            for(size_t i=0; i<global_jobs.size(); ++i) {
                auto& job = global_jobs[i];
                const auto& fragments = layer_fragments[job.layer_key];
                
                tls_indices.clear();
                pool.clear();

                if(job.is_batch) {
                    for(const auto& c : job.batch_clusters) tls_indices.insert(tls_indices.end(), c.begin(), c.end());
                } else {
                    tls_indices = job.chunk_indices;
                }

                std::sort(tls_indices.begin(), tls_indices.end(), [&](size_t a, size_t b) {
                    const auto& fa = fragments[a];
                    const auto& fb = fragments[b];
                    if(fa.file_id != fb.file_id) return fa.file_id < fb.file_id;
                    return fa.info.file_offset < fb.info.file_offset;
                });

                for(size_t idx : tls_indices) {
                    pool.push_back(read_path_from_memory(file_ptrs[fragments[idx].file_id], fragments[idx].info));
                }

                if(job.is_batch) {
                    const bool allow_sloped_seam_cleanup = !job.has_source_path;
                    normalize_paired_seam_caps(pool, m_seam_grid);
                    Clipper2Lib::Paths64 res = PolygonStitcher::stitch(pool);
                    pool.clear();
                    normalize_seam_adjacent_orthogonal_endpoints(res, m_seam_grid);
                    remove_seam_spikes(res, m_seam_grid);
                    remove_seam_only_vertices(res, m_seam_grid, allow_sloped_seam_cleanup);
                    res = PolygonMerger::stitch_point_touching_paths(std::move(res));
                    normalize_seam_adjacent_orthogonal_endpoints(res, m_seam_grid);
                    remove_seam_spikes(res, m_seam_grid);
                    remove_seam_only_vertices(res, m_seam_grid, allow_sloped_seam_cleanup);
                    if (job.has_source_path) {
                        auto src_it = source_paths_by_layer.find(job.layer_key);
                        if (src_it != source_paths_by_layer.end() &&
                            src_it->second.contains(job.source_path_hash)) {
                            restore_canonical_source_paths_or_collapse_seams(
                                res,
                                src_it->second.at(job.source_path_hash),
                                m_seam_grid
                            );
                        }
                    } else {
                        auto src_it = source_paths_by_layer.find(job.layer_key);
                        if (src_it != source_paths_by_layer.end()) {
                            collapse_seam_vertices_against_fragment_sources(
                                res,
                                tls_indices,
                                fragments,
                                src_it->second,
                                m_seam_grid
                            );
                        }
                    }
                    LayerPolygons stitched_layer = build_topology_for_paths(job.layer_key, std::move(res));

                    // Re-attach the source path's properties (set in the
                    // input via path_property_set_idx) to every healed
                    // path in this stitched layer. Property attribution
                    // survives only when the cluster has a unique source
                    // path; mixed-source clusters drop properties.
                    if (job.has_source_path && !stitched_layer.paths.empty()) {
                        auto prop_it = source_properties_by_layer.find(job.layer_key);
                        if (prop_it != source_properties_by_layer.end()) {
                            auto hash_it = prop_it->second.find(job.source_path_hash);
                            if (hash_it != prop_it->second.end()) {
                                stitched_layer.property_sets.push_back(hash_it->second);
                                stitched_layer.path_property_set_idx.assign(
                                    stitched_layer.paths.size(), 0);
                            }
                        }
                    }

                    auto& layer_out = thread_results[tid][job.layer_key];
                    append_layer_with_shift(layer_out, std::move(stitched_layer));
                } else {
                    chunk_results[i] = std::move(pool);
                }
            }
        }

        heal_stage("jobs_executed");

        std::unordered_map<uint32_t, LayerPolygons> final_layer_paths;
        for(auto& t_map : thread_results) {
            for(auto& kv : t_map) {
                auto& dest = final_layer_paths[kv.first];
                append_layer_with_shift(dest, std::move(kv.second));
            }
        }

        std::unordered_map<uint32_t, std::unordered_map<size_t, std::vector<size_t>>> reduction_map;
        for(size_t i=0; i<global_jobs.size(); ++i) {
            if(global_jobs[i].is_chunk) {
                reduction_map[global_jobs[i].layer_key][global_jobs[i].chunk_cluster_id].push_back(i);
            }
        }

        std::vector<std::pair<uint32_t, size_t>> chunks_to_reduce;
        for(const auto& l_kv : reduction_map) {
            for(const auto& c_kv : l_kv.second) chunks_to_reduce.push_back({l_kv.first, c_kv.first});
        }

        heal_stage("thread_results_merged");

        if (mem_debug) {
            std::vector<size_t> component_paths;
            component_paths.reserve(chunks_to_reduce.size());
            for (const auto& entry : chunks_to_reduce) {
                auto l_it = reduction_map.find(entry.first);
                if (l_it == reduction_map.end()) continue;
                auto c_it = l_it->second.find(entry.second);
                if (c_it == l_it->second.end()) continue;
                size_t paths = 0;
                for (size_t idx : c_it->second) paths += chunk_results[idx].size();
                component_paths.push_back(paths);
            }
            std::sort(component_paths.begin(), component_paths.end());
            const size_t n = component_paths.size();
            size_t total = 0;
            for (size_t v : component_paths) total += v;
            std::cout << "[MEM-DEBUG][heal] reduction_components=" << n
                      << " total_paths=" << total
                      << " min=" << (n ? component_paths.front() : 0)
                      << " median=" << (n ? component_paths[n / 2] : 0)
                      << " max=" << (n ? component_paths.back() : 0)
                      << " largest_share="
                      << (total ? (100.0 * component_paths.back() / total) : 0.0)
                      << "%" << std::endl;
        }

        std::vector<std::unordered_map<uint32_t, LayerPolygons>> reduction_thread_results(max_threads);

        #pragma omp parallel for schedule(dynamic)
        for(size_t i=0; i<chunks_to_reduce.size(); ++i) {
            uint32_t l_key = chunks_to_reduce[i].first;
            size_t c_id = chunks_to_reduce[i].second;
            auto l_it = reduction_map.find(l_key);
            if (l_it == reduction_map.end()) continue;
            auto c_it = l_it->second.find(c_id);
            if (c_it == l_it->second.end()) continue;
            const auto& job_indices = c_it->second;

            if (job_indices.empty()) continue;

            size_t total_paths = 0;
            for (size_t idx : job_indices) {
                total_paths += chunk_results[idx].size();
            }
            if (total_paths == 0) continue;

            std::vector<Clipper2Lib::Path64> pool;
            pool.reserve(total_paths);
            for(size_t idx : job_indices) {
                if(!chunk_results[idx].empty()) {
                    pool.insert(pool.end(),
                                std::make_move_iterator(chunk_results[idx].begin()),
                                std::make_move_iterator(chunk_results[idx].end()));
                    chunk_results[idx].clear();
                }
            }

            uint64_t cluster_source_path_hash = 0;
            bool cluster_has_source_path = !job_indices.empty();
            for (size_t job_idx : job_indices) {
                if (job_idx >= global_jobs.size()) continue;
                if (!global_jobs[job_idx].has_source_path) {
                    cluster_has_source_path = false;
                    cluster_source_path_hash = 0;
                    break;
                }
                const uint64_t sid = global_jobs[job_idx].source_path_hash;
                if (!cluster_has_source_path) {
                    break;
                }
                if (cluster_source_path_hash == 0) {
                    cluster_source_path_hash = sid;
                } else if (cluster_source_path_hash != sid) {
                    cluster_has_source_path = false;
                    cluster_source_path_hash = 0;
                    break;
                }
            }
            const bool allow_sloped_seam_cleanup = !cluster_has_source_path;
            normalize_paired_seam_caps(pool, m_seam_grid);
            Clipper2Lib::Paths64 merged = PolygonStitcher::stitch(pool);
            Clipper2Lib::Paths64().swap(pool);
            normalize_seam_adjacent_orthogonal_endpoints(merged, m_seam_grid);
            remove_seam_spikes(merged, m_seam_grid);
            remove_seam_only_vertices(merged, m_seam_grid, allow_sloped_seam_cleanup);
            merged = PolygonMerger::stitch_point_touching_paths(std::move(merged));
            normalize_seam_adjacent_orthogonal_endpoints(merged, m_seam_grid);
            remove_seam_spikes(merged, m_seam_grid);
            remove_seam_only_vertices(merged, m_seam_grid, allow_sloped_seam_cleanup);
            if (cluster_has_source_path) {
                auto src_it = source_paths_by_layer.find(l_key);
                if (src_it != source_paths_by_layer.end() &&
                    src_it->second.contains(cluster_source_path_hash)) {
                    restore_canonical_source_paths_or_collapse_seams(
                        merged,
                        src_it->second.at(cluster_source_path_hash),
                        m_seam_grid
                    );
                }
            } else {
                auto src_it = source_paths_by_layer.find(l_key);
                if (src_it != source_paths_by_layer.end()) {
                    const auto& fragments = layer_fragments[l_key];
                    std::vector<uint64_t> source_hash_sequence;
                    for (size_t job_idx : job_indices) {
                        if (job_idx >= global_jobs.size()) continue;
                        std::vector<uint64_t> chunk_hashes =
                            fragment_source_hashes(
                                global_jobs[job_idx].chunk_indices,
                                fragments
                            );
                        source_hash_sequence.insert(
                            source_hash_sequence.end(),
                            chunk_hashes.begin(),
                            chunk_hashes.end()
                        );
                    }
                    collapse_seam_vertices_against_source_sequence(
                        merged,
                        source_hash_sequence,
                        src_it->second,
                        m_seam_grid
                    );
                }
            }
            int tid = omp_get_thread_num();
            LayerPolygons stitched_layer = build_topology_for_paths(l_key, std::move(merged));
            if (cluster_has_source_path && !stitched_layer.paths.empty()) {
                auto prop_it = source_properties_by_layer.find(l_key);
                if (prop_it != source_properties_by_layer.end()) {
                    auto hash_it = prop_it->second.find(cluster_source_path_hash);
                    if (hash_it != prop_it->second.end()) {
                        stitched_layer.property_sets.push_back(hash_it->second);
                        stitched_layer.path_property_set_idx.assign(
                            stitched_layer.paths.size(), 0);
                    }
                }
            }
            auto& local_out = reduction_thread_results[tid][l_key];
            append_layer_with_shift(local_out, std::move(stitched_layer));
        }

        heal_stage("chunk_reduce_parallel");

        for (auto& t_map : reduction_thread_results) {
            for (auto& kv : t_map) {
                auto& dest = final_layer_paths[kv.first];
                append_layer_with_shift(dest, std::move(kv.second));
            }
        }
        heal_stage("chunk_reduce_fold");

        if (m_seam_grid.enabled) {
            for (auto& kv : final_layer_paths) {
                auto& layer = kv.second;
                if (layer.paths.size() < 2U) {
                    continue;
                }
                // Snapshot properties + per-path mapping + bbox of each
                // input path so we can re-attach properties after the
                // final stitch via spatial containment. Each input path
                // had an exact property_set; output paths may be merged
                // or split versions of those. We attribute each output
                // path to the input path whose bbox center it contains
                // (cheap heuristic that works because the per-cluster
                // healing already produced spatially-disjoint groups).
                std::vector<OutputPropertySet> saved_property_sets =
                    std::move(layer.property_sets);
                std::vector<int32_t> saved_path_property_set_idx =
                    std::move(layer.path_property_set_idx);
                struct InputPathRef {
                    int64_t cx;
                    int64_t cy;
                    int32_t property_set_idx;
                };
                std::vector<InputPathRef> input_refs;
                const bool had_properties = !saved_property_sets.empty();
                if (had_properties) {
                    input_refs.reserve(layer.paths.size());
                    for (size_t i = 0; i < layer.paths.size(); ++i) {
                        const auto& path = layer.paths[i];
                        if (path.empty()) {
                            input_refs.push_back({0, 0, -1});
                            continue;
                        }
                        int64_t min_x = path[0].x, min_y = path[0].y;
                        int64_t max_x = min_x, max_y = min_y;
                        for (const auto& pt : path) {
                            if (pt.x < min_x) min_x = pt.x;
                            if (pt.y < min_y) min_y = pt.y;
                            if (pt.x > max_x) max_x = pt.x;
                            if (pt.y > max_y) max_y = pt.y;
                        }
                        int32_t prop_idx = -1;
                        if (i < saved_path_property_set_idx.size()) {
                            prop_idx = saved_path_property_set_idx[i];
                        }
                        input_refs.push_back({
                            (min_x + max_x) / 2,
                            (min_y + max_y) / 2,
                            prop_idx,
                        });
                    }
                }
                auto seam_t = std::chrono::steady_clock::now();
                auto seam_lap = [&](const char* name, const Clipper2Lib::Paths64& ps) {
                    if (!mem_debug) return;
                    const auto now = std::chrono::steady_clock::now();
                    size_t pts = 0;
                    for (const auto& q : ps) pts += q.size();
                    std::cout << "[MEM-DEBUG][seam]   " << std::left << std::setw(26) << name
                              << " t=" << std::right << std::fixed << std::setprecision(1)
                              << std::chrono::duration<double, std::milli>(now - seam_t).count()
                              << " ms paths=" << ps.size() << " pts=" << pts << std::endl;
                    seam_t = now;
                };

                Clipper2Lib::Paths64 paths = std::move(layer.paths);
                normalize_paired_seam_caps(paths, m_seam_grid);
                seam_lap("normalize_paired_caps", paths);
                Clipper2Lib::Paths64 stitched = PolygonStitcher::stitch(paths);
                Clipper2Lib::Paths64().swap(paths);
                seam_lap("PolygonStitcher::stitch", stitched);
                normalize_seam_adjacent_orthogonal_endpoints(stitched, m_seam_grid);
                remove_seam_spikes(stitched, m_seam_grid);
                remove_seam_only_vertices(stitched, m_seam_grid);
                seam_lap("per_path_round1", stitched);
                stitched = PolygonMerger::stitch_point_touching_paths(std::move(stitched));
                seam_lap("stitch_point_touching", stitched);
                normalize_seam_adjacent_orthogonal_endpoints(stitched, m_seam_grid);
                remove_seam_spikes(stitched, m_seam_grid);
                remove_seam_only_vertices(stitched, m_seam_grid);
                seam_lap("per_path_round2", stitched);
                layer = build_topology_for_paths(kv.first, std::move(stitched));
                seam_lap("build_topology", layer.paths);
                if (had_properties && !layer.paths.empty()) {
                    layer.property_sets = std::move(saved_property_sets);
                    layer.path_property_set_idx.assign(layer.paths.size(), -1);
                    // For each output path, find the input path whose bbox
                    // center sits inside it; assign that input's property
                    // index. Output paths whose bbox doesn't contain any
                    // input center get -1.
                    for (size_t out_i = 0; out_i < layer.paths.size(); ++out_i) {
                        const auto& out_path = layer.paths[out_i];
                        if (out_path.empty()) continue;
                        int64_t omin_x = out_path[0].x, omin_y = out_path[0].y;
                        int64_t omax_x = omin_x, omax_y = omin_y;
                        for (const auto& pt : out_path) {
                            if (pt.x < omin_x) omin_x = pt.x;
                            if (pt.y < omin_y) omin_y = pt.y;
                            if (pt.x > omax_x) omax_x = pt.x;
                            if (pt.y > omax_y) omax_y = pt.y;
                        }
                        for (const auto& ref : input_refs) {
                            if (ref.property_set_idx < 0) continue;
                            if (ref.cx >= omin_x && ref.cx <= omax_x &&
                                ref.cy >= omin_y && ref.cy <= omax_y) {
                                layer.path_property_set_idx[out_i] = ref.property_set_idx;
                                break;
                            }
                        }
                    }
                }
            }
        }

        std::vector<uint32_t> final_layers;
        final_layers.reserve(final_layer_paths.size());
        for (const auto& kv : final_layer_paths) {
            final_layers.push_back(kv.first);
        }
        std::sort(final_layers.begin(), final_layers.end());

        heal_stage("seam_grid_stitch");

        std::vector<LayerPolygons> output;
        output.reserve(final_layers.size());
        for (uint32_t layer : final_layers) {
            LayerPolygons layer_output;
            auto it = final_layer_paths.find(layer);
            if (it == final_layer_paths.end()) {
                output.push_back(std::move(layer_output));
                continue;
            }
            layer_output = std::move(it->second);
            layer_output.layer_key = layer;
            // The merged answer puts off-grid 45deg staircase bars in their
            // canonical form (staircase45_canonicalizer.hpp); apply it to
            // healed (seam-crossing) rings too so tiled and in-tile bars
            // canonicalize identically.
            canonicalize_offgrid_45_paths(layer_output.paths);
            output.push_back(std::move(layer_output));
        }

        heal_stage("canonicalize_output");
        if (mem_debug) {
            std::cout << "[MEM-DEBUG][heal] TOTAL t="
                      << std::fixed << std::setprecision(1)
                      << std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - heal_t0
                         ).count()
                      << " ms" << std::endl;
        }
        return output;
    }

    void drop_redundant_source_provenance(LayerPolygons& layer) {
        if (layer.source_paths.empty() ||
            layer.source_path_idx.size() != layer.paths.size()) {
            return;
        }

        const size_t n_sources = layer.source_paths.size();
        std::vector<int32_t> emit_count(n_sources, 0);
        std::vector<int32_t> sole_path(n_sources, -1);
        for (size_t i = 0; i < layer.paths.size(); ++i) {
            const int32_t s = layer.source_path_idx[i];
            if (s >= 0 && static_cast<size_t>(s) < n_sources) {
                ++emit_count[static_cast<size_t>(s)];
                sole_path[static_cast<size_t>(s)] = static_cast<int32_t>(i);
            }
        }

        std::vector<int32_t> remap(n_sources, -1);
        size_t kept = 0;
        for (size_t s = 0; s < n_sources; ++s) {
            if (emit_count[s] == 0) {
                continue;  // dangling source: nothing references it
            }
            if (emit_count[s] == 1 &&
                layer.paths[static_cast<size_t>(sole_path[s])] == layer.source_paths[s]) {
                layer.source_path_idx[static_cast<size_t>(sole_path[s])] = -1;
                continue;  // emitted path IS the source contour
            }
            remap[s] = static_cast<int32_t>(kept++);
        }

        if (kept == 0) {
            layer.invalidate_source_provenance();
            return;
        }
        if (kept == n_sources) {
            return;
        }

        Clipper2Lib::Paths64 compacted;
        compacted.reserve(kept);
        for (size_t s = 0; s < n_sources; ++s) {
            if (remap[s] >= 0) {
                compacted.push_back(std::move(layer.source_paths[s]));
            }
        }
        layer.source_paths = std::move(compacted);
        for (auto& idx : layer.source_path_idx) {
            if (idx >= 0 && static_cast<size_t>(idx) < n_sources) {
                idx = remap[static_cast<size_t>(idx)];
            }
        }
    }

}  // namespace davinci::geometry
