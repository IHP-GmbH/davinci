.. _api-layer:

Layer
=====

Every command of the engine is a method or a property of :class:`davinci.Layer`.
This page lists all of them, grouped the way :doc:`../commands/index` groups
the command surface; each entry renders the engine's own docstring. Read the
command reference for semantics and the guide for the model; come here for the
exact signature and the engine's notes on an option.

**A command's answer is a subclass.** The C++ route answers with
``davinci.cpproute.CppLayer`` (or a
subclass of it when the layer is kept per cell), a
:class:`davinci.Layer` that holds the geometry core's handle and builds its
columns the first time something reads one. ``isinstance(answer,
davinci.Layer)`` holds and every method below is the same; only
``type(answer) is davinci.Layer`` differs. ``davinci.cpproute.route_counts()``
returns how many calls each routed command answered, and a routed run prints
that summary to stderr at exit.
See :doc:`../internals/cpp_route`.

.. contents:: On this page
   :local:
   :depth: 1

.. autoclass:: davinci.Layer
   :show-inheritance:

Identity and type
-----------------

What kind of layer this is and where it came from. All of these are properties except the two ``is_*`` calls; see :doc:`../commands/how_to_read` for the property-versus-call rule.

.. autoproperty:: davinci.Layer.lay_type
.. autoproperty:: davinci.Layer.lay_id
.. autoproperty:: davinci.Layer.layer
.. autoproperty:: davinci.Layer.datatype
.. autoproperty:: davinci.Layer.layout
.. autoproperty:: davinci.Layer.valid
.. autoproperty:: davinci.Layer.is_ref
.. autoproperty:: davinci.Layer.index_ref
.. autoproperty:: davinci.Layer.size
.. autoproperty:: davinci.Layer.coord_dtype
.. automethod:: davinci.Layer.is_edge_pairs
.. automethod:: davinci.Layer.is_raw

The columns
-----------

A layer *is* its arrays. These hand out the typed column blocks (:doc:`arrays`) and the raw ragged vertex stream; see :doc:`../guide/column_blocks` and :doc:`../guide/reading_layer`.

.. autoproperty:: davinci.Layer.x
.. autoproperty:: davinci.Layer.y
.. automethod:: davinci.Layer.rows_with_vertices

.. autoproperty:: davinci.Layer.sizes
.. autoproperty:: davinci.Layer.offsets
.. autoproperty:: davinci.Layer.starts
.. automethod:: davinci.Layer.vertices_of
.. automethod:: davinci.Layer.row_vertices
.. automethod:: davinci.Layer.edges
.. autoproperty:: davinci.Layer.polygon_array
.. autoproperty:: davinci.Layer.merged_polygon_array
.. autoproperty:: davinci.Layer.edge_array
.. autoproperty:: davinci.Layer.edge_pair_array
.. autoproperty:: davinci.Layer.text_array
.. autoproperty:: davinci.Layer.edge_owner_id
.. autoproperty:: davinci.Layer.local_bbox_array
.. autoproperty:: davinci.Layer.deep_bbox_array
.. autoproperty:: davinci.Layer.net_ids
.. autoproperty:: davinci.Layer.props

Whole-layer answers
-------------------

Scalars about the layer as a whole -- exact integers and :class:`~davinci.ScaledInteger` values; the two exceptions are :attr:`~davinci.Layer.flatness_ratio`, a float, and :attr:`~davinci.Layer.multiplicity`, a per-cell NumPy array. See :doc:`../guide/whole_layer_answers` and :doc:`../commands/measurements`.

.. automethod:: davinci.Layer.area
.. automethod:: davinci.Layer.perimeter
.. autoproperty:: davinci.Layer.bbox
.. automethod:: davinci.Layer.is_empty
.. automethod:: davinci.Layer.count
.. automethod:: davinci.Layer.hier_count
.. autoproperty:: davinci.Layer.multiplicity
.. automethod:: davinci.Layer.multiplicity_totals
.. autoproperty:: davinci.Layer.flatness_ratio
.. autoproperty:: davinci.Layer.merge_route

Merging, hierarchy and flattening
---------------------------------

The merge, the interaction map that drives it, and the explicit flatten; see :doc:`../guide/hierarchical_merge`, :doc:`../guide/interaction_groups` and :doc:`../guide/flattening`.

.. automethod:: davinci.Layer.merged
.. automethod:: davinci.Layer.raw
.. automethod:: davinci.Layer.as_flat
.. automethod:: davinci.Layer.flatten
.. automethod:: davinci.Layer.find_polygon_interactions
.. automethod:: davinci.Layer.find_interaction_groups
.. automethod:: davinci.Layer.merge_interaction_groups
.. autoproperty:: davinci.Layer.polygon_interactions_array
.. autoproperty:: davinci.Layer.lattice_interactions_array
.. autoproperty:: davinci.Layer.interaction_groups_csr

Combining layers
----------------

The booleans and the concatenation; see :doc:`../commands/combining_layers`.
The operators are the reference's spellings of the named methods:

==========  ====================================
operator    method
==========  ====================================
``a & b``   :meth:`~davinci.Layer.and_`
``a - b``   :meth:`~davinci.Layer.not_`
``a | b``   :meth:`~davinci.Layer.or_`
``a + b``   :meth:`~davinci.Layer.join` -- concatenated, not merged
==========  ====================================

Write the exclusive or as :meth:`~davinci.Layer.xor`; it answers on every
layer.

.. automethod:: davinci.Layer.and_
.. automethod:: davinci.Layer.or_
.. automethod:: davinci.Layer.not_
.. automethod:: davinci.Layer.xor
.. automethod:: davinci.Layer.andnot
.. automethod:: davinci.Layer.join

Sizing, transforms and morphology
---------------------------------

Commands that generate new coordinates from the receiver; see :doc:`../commands/sizing_transforms`.

.. automethod:: davinci.Layer.sized
.. automethod:: davinci.Layer.smoothed
.. automethod:: davinci.Layer.rounded_corners
.. automethod:: davinci.Layer.moved
.. automethod:: davinci.Layer.move
.. automethod:: davinci.Layer.rotated
.. automethod:: davinci.Layer.rotate
.. automethod:: davinci.Layer.scaled
.. automethod:: davinci.Layer.transformed
.. automethod:: davinci.Layer.snapped
.. automethod:: davinci.Layer.snap
.. automethod:: davinci.Layer.hulls
.. automethod:: davinci.Layer.holes
.. automethod:: davinci.Layer.extents
.. automethod:: davinci.Layer.middle
.. automethod:: davinci.Layer.corners
.. automethod:: davinci.Layer.extent_refs

Row filters
-----------

Keep rows by what they measure or what shape they are; every ``with_*`` has a ``without_*`` complement. See :doc:`../commands/row_filters`.

.. automethod:: davinci.Layer.with_area
.. automethod:: davinci.Layer.without_area
.. automethod:: davinci.Layer.with_perimeter
.. automethod:: davinci.Layer.without_perimeter
.. automethod:: davinci.Layer.with_bbox_width
.. automethod:: davinci.Layer.without_bbox_width
.. automethod:: davinci.Layer.with_bbox_height
.. automethod:: davinci.Layer.without_bbox_height
.. automethod:: davinci.Layer.with_bbox_min
.. automethod:: davinci.Layer.without_bbox_min
.. automethod:: davinci.Layer.with_bbox_max
.. automethod:: davinci.Layer.without_bbox_max
.. automethod:: davinci.Layer.with_holes
.. automethod:: davinci.Layer.without_holes
.. automethod:: davinci.Layer.with_area_ratio
.. automethod:: davinci.Layer.without_area_ratio
.. automethod:: davinci.Layer.area_ratio
.. automethod:: davinci.Layer.with_bbox_aspect_ratio
.. automethod:: davinci.Layer.without_bbox_aspect_ratio
.. automethod:: davinci.Layer.bbox_aspect_ratio
.. automethod:: davinci.Layer.with_relative_height
.. automethod:: davinci.Layer.without_relative_height
.. automethod:: davinci.Layer.rectangles
.. automethod:: davinci.Layer.non_rectangles
.. automethod:: davinci.Layer.squares
.. automethod:: davinci.Layer.non_squares
.. automethod:: davinci.Layer.rectilinear
.. automethod:: davinci.Layer.non_rectilinear

Relational selectors
--------------------

Keep rows by their relation to another layer, in the reference's four spellings; see :doc:`../commands/relational_selectors`.

.. automethod:: davinci.Layer.interacting
.. automethod:: davinci.Layer.not_interacting
.. automethod:: davinci.Layer.select_interacting
.. automethod:: davinci.Layer.select_not_interacting
.. automethod:: davinci.Layer.split_interacting
.. automethod:: davinci.Layer.overlapping
.. automethod:: davinci.Layer.not_overlapping
.. automethod:: davinci.Layer.select_overlapping
.. automethod:: davinci.Layer.select_not_overlapping
.. automethod:: davinci.Layer.split_overlapping
.. automethod:: davinci.Layer.inside
.. automethod:: davinci.Layer.not_inside
.. automethod:: davinci.Layer.select_inside
.. automethod:: davinci.Layer.select_not_inside
.. automethod:: davinci.Layer.split_inside
.. automethod:: davinci.Layer.outside
.. automethod:: davinci.Layer.not_outside
.. automethod:: davinci.Layer.select_outside
.. automethod:: davinci.Layer.select_not_outside
.. automethod:: davinci.Layer.split_outside
.. automethod:: davinci.Layer.covering
.. automethod:: davinci.Layer.not_covering
.. automethod:: davinci.Layer.select_covering
.. automethod:: davinci.Layer.select_not_covering
.. automethod:: davinci.Layer.split_covering
.. automethod:: davinci.Layer.in_
.. automethod:: davinci.Layer.not_in
.. automethod:: davinci.Layer.in_and_out
.. automethod:: davinci.Layer.pull_interacting
.. automethod:: davinci.Layer.pull_overlapping
.. automethod:: davinci.Layer.pull_inside
.. automethod:: davinci.Layer.if_all
.. automethod:: davinci.Layer.if_any
.. automethod:: davinci.Layer.if_none
.. automethod:: davinci.Layer.select
.. automethod:: davinci.Layer.select_edges

Edge commands
-------------

Commands that take or make an edge layer; see :doc:`../commands/edges`.

.. automethod:: davinci.Layer.to_edges
.. automethod:: davinci.Layer.inside_part
.. automethod:: davinci.Layer.outside_part
.. automethod:: davinci.Layer.inside_outside_part
.. automethod:: davinci.Layer.centers
.. automethod:: davinci.Layer.start_segments
.. automethod:: davinci.Layer.end_segments
.. automethod:: davinci.Layer.extended
.. automethod:: davinci.Layer.extended_in
.. automethod:: davinci.Layer.extended_out
.. automethod:: davinci.Layer.intersections
.. automethod:: davinci.Layer.with_length
.. automethod:: davinci.Layer.without_length
.. automethod:: davinci.Layer.with_angle
.. automethod:: davinci.Layer.without_angle

Edge-pair commands
------------------

Reading the edge pairs a check returns; see :doc:`../commands/edge_pairs`.

.. automethod:: davinci.Layer.polygons
.. automethod:: davinci.Layer.first_edges
.. automethod:: davinci.Layer.second_edges
.. automethod:: davinci.Layer.with_distance
.. automethod:: davinci.Layer.without_distance
.. automethod:: davinci.Layer.with_internal_angle
.. automethod:: davinci.Layer.without_internal_angle

Checks
------

The distance checks, ``ongrid``, the expression form and the raw-polygon
winding check; see :doc:`../commands/checks`.

.. automethod:: davinci.Layer.width
.. automethod:: davinci.Layer.space
.. automethod:: davinci.Layer.notch
.. automethod:: davinci.Layer.isolated
.. automethod:: davinci.Layer.separation
.. automethod:: davinci.Layer.sep
.. automethod:: davinci.Layer.overlap
.. automethod:: davinci.Layer.enclosing
.. automethod:: davinci.Layer.enclosed
.. automethod:: davinci.Layer.ongrid
.. automethod:: davinci.Layer.drc
.. automethod:: davinci.Layer.strange_polygon_check

Labels
------

Selecting labels by text; see :doc:`../commands/labels`.

.. automethod:: davinci.Layer.texts
.. automethod:: davinci.Layer.texts_not

Connectivity
------------

The per-row net ids of the newest netter; see :doc:`../commands/connectivity_antenna`.

.. automethod:: davinci.Layer.nets

Properties
----------

Computed per-row annotations and the expression language; see :doc:`../commands/properties`.

.. automethod:: davinci.Layer.evaluate
.. automethod:: davinci.Layer.selected_if
.. automethod:: davinci.Layer.select_if
.. automethod:: davinci.Layer.split_if
.. automethod:: davinci.Layer.select_props
.. automethod:: davinci.Layer.map_props
.. automethod:: davinci.Layer.remove_props
.. automethod:: davinci.Layer.merged_props
.. automethod:: davinci.Layer.merge_props

Density and fill
----------------

The tiled density scan and the fill placer; see :doc:`../commands/density` and :doc:`../commands/fill`.

.. automethod:: davinci.Layer.with_density
.. automethod:: davinci.Layer.without_density
.. automethod:: davinci.Layer.fill
.. automethod:: davinci.Layer.fill_with_left

Output and lifecycle
--------------------

Writing into the declared report, and releasing a reference; see :doc:`../commands/output` and :doc:`../guide/memory_lifecycle`.

.. automethod:: davinci.Layer.output
.. automethod:: davinci.Layer.forget

Constructors
------------

Building a layer from arrays you already hold. These are the engine's own entry points for generated geometry; a deck normally never needs them.

.. automethod:: davinci.Layer.from_vertices
.. automethod:: davinci.Layer.from_rings
.. automethod:: davinci.Layer.from_edge_array
.. automethod:: davinci.Layer.from_edge_pairs

How ``Layer`` is assembled
--------------------------

The class is composed from mixins, one per command family, so a family's
implementation lives in one module. The mixins are not part of the public API
-- nothing constructs or imports them -- and are listed here only so the
inheritance line above resolves and a contributor knows which file holds a
command. Four of them (``RowSelectsMixin``, ``PolygonBuildMixin``,
``MeasureMixin``, ``SelectSplitMixin``) take part of their bodies from a
same-named mixin in ``davinci._command_bodies``; the C++ route's own command
code is in ``davinci.cpproute`` and the modules it imports.

.. autoclass:: davinci.selects.RowSelectsMixin
.. autoclass:: davinci.splitsel.SelectSplitMixin
.. autoclass:: davinci.builders.PolygonBuildMixin
.. autoclass:: davinci.checks.DistanceChecksMixin
.. autoclass:: davinci.drcexpr.DrcExprMixin
.. autoclass:: davinci.conversions.EdgePairConversionMixin
.. autoclass:: davinci.density.DensityMixin
.. autoclass:: davinci.evaluate.PropertyCommandsMixin
.. autoclass:: davinci.measure.MeasureMixin
.. autoclass:: davinci.interactions.InteractionMapMixin
.. autoclass:: davinci.rawreport.RawReportMixin
