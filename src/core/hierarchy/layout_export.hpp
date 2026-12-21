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

#pragma once

#include <Python.h>

#include "hierarchy/layout_database.hpp"
#include "io/layout_probe_classify.hpp"

#include <algorithm>

namespace davinci::hierarchy {

// Consume the caller's int conversions in order, remembering the first range
// error until all later conversions succeed. Only cell IDs survive admission.
inline PyObject* accept_top_ids(LayoutDatabase& db, PyObject* values) {
    struct Decref {
        void operator()(PyObject* value) const { Py_DECREF(value); }
    };
    using Argument = std::unique_ptr<PyObject, Decref>;
    std::vector<CellId> ids;
    Argument iterator(PyObject_GetIter(values));
    if (!iterator) return nullptr;
    Argument invalid;
    while (auto* next = PyIter_Next(iterator.get())) {
        Argument item(next);
        if (!PyLong_CheckExact(item.get())) {
            item.reset(PyObject_CallOneArg(reinterpret_cast<PyObject*>(&PyLong_Type), item.get()));
            if (!item) return nullptr;
        }
        if (invalid) continue;
        int overflow = 0;
        const auto id = PyLong_AsLongLongAndOverflow(item.get(), &overflow);
        if (overflow || id < 0 || static_cast<unsigned long long>(id) >= db.cells().size()) {
            invalid = std::move(item);
        } else {
            ids.push_back(static_cast<CellId>(id));
        }
    }
    if (PyErr_Occurred()) return nullptr;
    if (invalid) return invalid.release();
    db.set_chosen_tops(std::move(ids));
    Py_RETURN_NONE;
}

// Reuse individually exported names by identity, then decode unfilled slots
// in file order. Cells.name caches canonical non-negative integer indices.
inline int export_cell_names(const std::vector<CellRecord>& cells, PyObject* indexed,
                             PyObject* names) {
    Py_ssize_t pos = 0;
    PyObject *key, *name;
    bool generic = false;
    while (indexed != Py_None && PyDict_Next(indexed, &pos, &key, &name)) {
        if (!PyLong_CheckExact(key)) {
            generic = true;
            continue;
        }
        int overflow = 0;
        const auto index = PyLong_AsLongLongAndOverflow(key, &overflow);
        if (!overflow && index >= 0 && static_cast<size_t>(index) < cells.size()) {
            PyList_SET_ITEM(names, index, Py_NewRef(name));
        }
    }
    auto** out = PySequence_Fast_ITEMS(names);
    size_t row = 0;
    const bool complete = std::all_of(cells.begin(), cells.end(), [&](const CellRecord& cell) {
        auto*& slot = out[row++];
        // Callers can also supply keys comparing equal to an integer index.
        if (!slot && generic) {
            PyObject* index = PyLong_FromSize_t(row - 1);
            if (!index) return false;
            PyObject* cached = PyDict_GetItemWithError(indexed, index);
            Py_DECREF(index);
            if (cached) slot = Py_NewRef(cached);
            else if (PyErr_Occurred()) return false;
        }
        if (!slot) slot = PyUnicode_DecodeUTF8(cell.name.data(), cell.name.size(), "strict");
        return slot != nullptr;
    });
    return complete ? 0 : -1;
}

// Export stable diagnostic strings into two fresh lists with uninitialized slots.
inline void export_classifier_names(const std::vector<io::LayerFormDecision>& decisions,
                                    PyObject* forms, PyObject* reasons,
                                    PyObject* form_names, PyObject* reason_names) {
    auto** form = PySequence_Fast_ITEMS(forms);
    auto** reason = PySequence_Fast_ITEMS(reasons);
    std::for_each(decisions.begin(), decisions.end(), [&](const auto& row) {
        *form++ = Py_NewRef(PyTuple_GET_ITEM(form_names, static_cast<unsigned>(row.form)));
        *reason++ = Py_NewRef(PyTuple_GET_ITEM(reason_names, static_cast<unsigned>(row.reason)));
    });
}

} // namespace davinci::hierarchy
