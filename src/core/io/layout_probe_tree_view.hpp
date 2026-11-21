/*
 * Davinci
 * Copyright (C) 2026  Davinci Authors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#pragma once

#include "hierarchy/placement_tree.hpp"
#include "io/layout_probe_profile.hpp"

// The profile's view of a hierarchy::PlacementTree (see ProfileTreeView):
// each method forwards to the tree. Header-only, and included only where the
// tree is linked (the Python extension), so the profile itself carries no
// link dependency on the tree.

namespace davinci::hierarchy {

class PlacementTreeProfileView final : public ProfileTreeView {
public:
    PlacementTreeProfileView(const PlacementTree& tree, const LayoutDatabase& database)
        : m_tree(tree), m_database(database) {}

    uint32_t cell_count() const override { return m_tree.cell_count(); }
    uint32_t top_cell() const override { return m_tree.top_cell(); }
    uint16_t max_level() const override { return m_tree.max_level(); }
    const std::vector<uint16_t>& levels() const override { return m_tree.levels(); }
    const std::vector<uint8_t>& reached() const override { return m_tree.reached(); }
    const std::vector<uint64_t>& multiplicity() const override {
        return m_tree.multiplicity();
    }
    uint32_t single_row_count() const override { return m_tree.single_row_count(); }
    uint32_t lattice_row_count() const override { return m_tree.lattice_row_count(); }
    bool is_lattice(uint32_t ref) const override { return m_tree.is_lattice(ref); }
    const uint32_t* outgoing_begin(uint32_t cell) const override {
        return m_tree.outgoing_begin(cell);
    }
    const uint32_t* outgoing_end(uint32_t cell) const override {
        return m_tree.outgoing_end(cell);
    }
    const uint32_t* incoming_begin(uint32_t cell) const override {
        return m_tree.incoming_begin(cell);
    }
    const uint32_t* incoming_end(uint32_t cell) const override {
        return m_tree.incoming_end(cell);
    }
    uint32_t parent_cell(uint32_t ref) const override { return m_tree.parent_cell(ref); }
    uint32_t child_cell(uint32_t ref) const override { return m_tree.child_cell(ref); }
    uint64_t site_count(uint32_t ref) const override { return m_tree.site_count(ref); }

    ProfileTreeBox box_through_placement(uint32_t ref,
                                         const ProfileTreeBox& box) const override {
        CoordBox in;
        in.x0 = box.x0; in.y0 = box.y0; in.x1 = box.x1; in.y1 = box.y1;
        const CoordBox out = m_tree.box_through_placement(ref, in);
        return ProfileTreeBox {out.x0, out.y0, out.x1, out.y1};
    }

    ProfileSite site(uint32_t ref, uint64_t site_index) const override {
        const PlacedTransform<int64_t> t =
            m_tree.compose<int64_t>(ref, site_index, m_tree.identity<int64_t>());
        ProfileSite out;
        out.orthogonal = t.orthogonal;
        out.m00 = t.m00; out.m01 = t.m01; out.m10 = t.m10; out.m11 = t.m11;
        out.dx = t.dx; out.dy = t.dy;
        return out;
    }

    uint64_t lattice_columns(uint32_t ref) const override { return lattice_count(ref, true); }
    uint64_t lattice_rows(uint32_t ref) const override { return lattice_count(ref, false); }

private:
    // A lattice row's column or row count, from the design's array table.
    uint64_t lattice_count(uint32_t ref, bool columns) const {
        if (!m_tree.is_lattice(ref)) return 1;
        const ArrayInstanceArray& arrays = m_database.geometry().design.arrays;
        const uint32_t row = ref - m_tree.single_row_count();
        return columns ? arrays.columns[row] : arrays.rows[row];
    }

    const PlacementTree& m_tree;
    const LayoutDatabase& m_database;
};

} // namespace davinci::hierarchy
