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
#include <memory>

namespace davinci::hierarchy::binding {

// The interpreter owns weak references and the arbitrary registry IDs supplied
// by callers. Keep them visible to cyclic GC while operating on the full list
// under the GIL. A dependent can destroy or register other handles in a hook.
struct DecRef {
    void operator()(PyObject* value) const { Py_XDECREF(value); }
};
using ObserverRef = std::unique_ptr<PyObject, DecRef>;

inline ObserverRef acquire_observer(PyObject* ref) {
#if PY_VERSION_HEX >= 0x030d0000
    PyObject* held = nullptr;
    if (PyWeakref_GetRef(ref, &held) < 0) return {};
    return ObserverRef(held);
#else
    PyObject* object = PyWeakref_GetObject(ref);
    if (!object || object == Py_None) return {};
    Py_INCREF(object);
    return ObserverRef(object);
#endif
}

inline PyObject* live_dependents(PyObject* entries, PyObject* store, bool* pending) {
    Py_INCREF(entries);
    ObserverRef snapshot(entries);
    ObserverRef output(PyList_New(0));
    if (!output) return nullptr;
    *pending = false;
    const Py_ssize_t count = PyList_GET_SIZE(entries);
    for (Py_ssize_t i = 0; i < count; ++i) {
        PyObject* entry = PyList_GET_ITEM(entries, i);
        PyObject* ref = PyTuple_GET_ITEM(entry, 0);
        PyObject* id = PyTuple_GET_ITEM(entry, 1);
        if (!acquire_observer(ref)) {
            if (PyErr_Occurred()) return nullptr;
            if (id == Py_None) continue;
            ObserverRef alive(PyObject_CallMethod(store, "is_live", "(O)", id));
            if (!alive) return nullptr;
            int truth = PyObject_IsTrue(alive.get());
            if (truth < 0) return nullptr;
            if (!truth) continue;
            *pending = true;
        }
        if (PyList_Append(output.get(), entry) < 0) return nullptr;
    }
    return output.release();
}

inline PyObject* register_dependent(PyObject* entries, PyObject* store,
                                    PyObject* object, PyObject* id, PyObject* callback,
                                    bool* dirty, bool* pending) {
    bool scan = *dirty || *pending;
    bool still_pending = false;
    ObserverRef kept;
    if (scan) {
        // Hooks running during compaction may mark the new list dirty again.
        *dirty = false;
        kept.reset(live_dependents(entries, store, &still_pending));
    } else {
        Py_INCREF(entries);
        kept.reset(entries);
    }
    if (kept) {
        ObserverRef ref(PyWeakref_NewRef(object, callback));
        ObserverRef row(ref ? PyTuple_Pack(2, ref.get(), id) : nullptr);
        if (row && PyList_Append(kept.get(), row.get()) == 0) {
            *pending = still_pending;
            return kept.release();
        }
    }
    if (scan) *dirty = true;
    return nullptr;
}

inline int invalidate_ref(PyObject* ref) {
    auto object = acquire_observer(ref);
    if (!object) return PyErr_Occurred() ? -1 : 0;
    ObserverRef done(PyObject_CallMethod(object.get(), "_invalidate", nullptr));
    return done ? 0 : -1;
}

inline int invalidate_dependents(PyObject* entries, PyObject* store) {
    const Py_ssize_t count = PyList_GET_SIZE(entries);
    for (Py_ssize_t i = 0; i < count; ++i) {
        PyObject* entry = PyList_GET_ITEM(entries, i);
        PyObject* id = PyTuple_GET_ITEM(entry, 1);
        if (id != Py_None) {
            ObserverRef dropped(PyObject_CallMethod(store, "drop_generated", "(O)", id));
            if (!dropped) return -1;
        }
        if (invalidate_ref(PyTuple_GET_ITEM(entry, 0)) < 0) return -1;
    }
    return 0;
}

} // namespace davinci::hierarchy::binding
