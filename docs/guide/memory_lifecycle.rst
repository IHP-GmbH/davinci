.. _usage-16-memory-and-lifecycle:

Memory and lifecycle
====================

Which layers hold memory, which only point at it, and what
:meth:`~davinci.Layer.forget` does to each. The short version: ``forget()``
releases what nobody else needs -- a **reference** drops its index array, a
command's answer (a **generated owner**) drops its columns -- while a layer
**read** from the layout, and a view another layer keeps, stay usable until
the layout closes. A layer can be read from a layout once.

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)

What ``forget()`` answers
-------------------------

.. list-table::
   :header-rows: 1

   * - the layer
     - ``forget()``
   * - a reference (``polygon_ref``, ``edge_ref``, ...)
     - ``False``: its index array is dropped and the layer is invalid
   * - a generated owner (a boolean's, a sizing's, any command's answer)
     - ``True``: its columns, caches and route handles are released and the
       layer is invalid
   * - a layer read from the layout
     - ``None``: nothing happens; the read stays whole
   * - a view another layer keeps (``merged()``, ``as_flat()``)
     - ``None``: it goes with the layer that keeps it

``None`` is not ``False``: ``False`` means "dropped, and it held no
geometry", ``None`` means "nothing happened". Forgetting a layer that is
already forgotten raises: asking a dead handle to do anything is a caller
error, whichever kind it was.

A read stays
------------

A read's rows view the layout's buffers, other layers share them, and the
layout releases them, not the layer. ``forget()`` on a read therefore does
nothing: the read keeps its rows, its merged view and its flat region, and
stays usable until the layout
closes:

.. doctest::

   >>> print(metal1.forget())
   None
   >>> metal1.size, metal1.valid
   (5, True)

A generated owner is released
-----------------------------

A command's answer owns its columns, and ``forget()`` releases them now. A
reference taken from it before the call keeps the store record the rows live
in, so it reads the same rows as before; the record goes with the last layer
that names it:

.. doctest::

   >>> grown = metal1.sized(0.1)              # a generated owner
   >>> part = grown.select([0])                # a reference into it
   >>> grown.is_ref, grown.forget()
   (False, True)
   >>> grown.valid, part.valid
   (False, True)

Rule decks call ``forget()`` on their intermediate results, and on a large
design that is where the memory comes back: an owner a deck has finished
splitting no longer stays resident for the rest of the run.

References drop their index
---------------------------

A reference holds nothing but an index array. ``forget()`` drops it and
answers ``False`` -- there was no geometry to return. The layer it named is
untouched, and the reference itself is dead:

.. doctest::

   >>> sel = metal1.select([0, 2, 4])      # a "polygon_ref"
   >>> sel.lay_type, sel.is_ref, sel.x is metal1.x
   ('polygon_ref', True, True)
   >>> sel.forget()
   False
   >>> sel.valid
   False
   >>> sel.size
   Traceback (most recent call last):
   RuntimeError: layer 8/0 has been forgotten -- its arrays viewed engine memory that is now released. ...
   >>> metal1.size
   5

A reference copies no geometry: ``sel.x is metal1.x``, and its vertices are
gathered only inside a kernel call. So keeping selections around costs one
index array each, not one layer each.

Views stay with their layer
---------------------------

The merged view :meth:`~davinci.Layer.merged` hands out and the flat view
:meth:`~davinci.Layer.as_flat` hands out are kept by the layer they came from
and go with it; ``forget()`` leaves them alone, because selections of a view
name its rows and a rebuilt view would be other rows to them. A command may
also answer its own receiver -- ``merged()`` of an empty layer, ``as_flat()``
of a flat one, ``evaluate()`` with nothing to skip -- and then ``forget()`` on
the answer is ``forget()`` on the receiver.

A generated layer's rows live in the layout's store for as long as some layer
names them: its owner, a reference into it, or an edge layer derived from it.
When the last of them dies or is forgotten, the rows go too.

.. note::

   The engine frees a layout's buffers when the :class:`davinci.Layout` is
   released and no column taken from it is still held: a bare ``layer.x``
   kept after its layer and layout are gone keeps the buffers it views, and
   reads the values it was taken with.

One read per layer
------------------

.. warning::

   **A layer may be read once per** :class:`~davinci.Layout`. A second
   ``read_layer`` of the same layer and datatype is refused rather than
   handing out a second handle onto the same arrays -- two handles onto one
   buffer is the shape of a use-after-free. Keep the handle you have: a deck
   reads its layers in one place and passes them to its rules.

   .. doctest::

      >>> layout.read_layer(8, 0)
      Traceback (most recent call last):
      RuntimeError: layer 8/0 has already been read (5 polygons). ...

A second :class:`~davinci.Layout` of the same file is a different open with
its own buffers, and reads the layer again without objection.

.. seealso::

   :doc:`selecting_rows`
      What a reference is and what it costs.
   :doc:`reading_layer`
      The single-read rule from the reader's side.
   :doc:`settings`
      ``max_memory_gb`` and ``memory_headroom()`` -- bounding the transients
      a run may take.
   KLayout
      KLayout's ``Region#forget`` (and the DRC ``forget`` statement) releases a
      layer's shapes; Davinci's ``forget`` releases a reference or a
      generated layer, and leaves a read to its layout.
