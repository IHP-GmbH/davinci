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
import hashlib as _sp10_hashlib
import json as _sp10_json
import os as _sp10_os
import platform as _sp10_platform
import sys as _sp10_sys
import tempfile as _sp10_tempfile

from cpython.number cimport PyIndex_Check
from libc.limits cimport INT_MAX, INT_MIN


cdef class _SP10CacheOwner:
    pass


cdef _SP10CacheOwner _sp10_state = _SP10CacheOwner()


cdef tuple _sp10_path_arg(path):
    if type(path) is int and path != -1 and INT_MIN <= path <= INT_MAX:
        return path, b'', path
    if not PyIndex_Check(path) and hasattr(type(path), '__fspath__'):
        path = _sp10_os.fspath(path)
    if type(path) is str or type(path) is bytes:
        raw = _sp10_os.fsencode(path)
        if b'\0' not in raw:
            return path, raw, -1
    # The interpreter handles its reserved fd -1, overflow and caller-defined
    # index protocols in the original stat or statvfs call.
    return path, None, -1


cdef SP10File _sp10_stat(path) except *:
    cdef string raw
    cdef int fd
    cdef SP10File info
    path, encoded, fd = _sp10_path_arg(path)
    if encoded is None:
        st = _sp10_os.stat(path)
        info.device, info.inode, info.size = st.st_dev, st.st_ino, st.st_size
        info.seconds, info.nanos = divmod(st.st_mtime_ns, 1_000_000_000)
        info.error = 0
        return info
    raw = encoded
    with nogil:
        info = sp10_stat(raw, fd, fd != -1)
    if info.error:
        raise OSError(info.error, _sp10_os.strerror(info.error), path)
    return info


cdef tuple _sp10_file_tuple(SP10File info):
    return (info.device, info.inode, info.size, int(info.seconds) * 1_000_000_000 + info.nanos)


def _sp10_file_identity(path):
    return _sp10_file_tuple(_sp10_stat(path))


def _sp10_parent_device(path):
    parent = _sp10_os.path.dirname(_sp10_os.path.abspath(path)) or _sp10_os.curdir
    return parent, _sp10_stat(parent).device


cdef vector[int] _sp10_cpus() except *:
    cdef int error = 0
    cdef vector[int] cpus = sp10_affinity(error)
    if error:
        raise OSError(error, _sp10_os.strerror(error))
    return move(cpus)


cdef SP10Key _sp10_digest(bytes representation):
    cdef SP10Key key
    key.digest = _sp10_hashlib.sha256(representation).hexdigest().encode("ascii")
    key.directory = _sp10_os.fsencode(_sp10_tempfile.gettempdir())
    return key


cdef object _sp10_identity(path, user, runtime, module, SP10Key* key):
    from davinci import _core
    cdef SP10Identity identity
    parent, identity.device = _sp10_parent_device(path)
    identity.cpus = _sp10_cpus()
    identity.core = _sp10_stat(_core.__file__)
    identity.module = _sp10_stat(module)
    runtime = int(runtime)
    machine, node = _sp10_platform.machine(), _sp10_platform.node()
    available = _sp11_availability()
    user = int(user)
    version = _sp10_sys.version_info[:3]
    if key == NULL:
        return (1, (machine, node, tuple(identity.cpus), available),
                (_sp10_file_tuple(identity.core), _sp10_file_tuple(identity.module)),
                (version, runtime), identity.device, user)
    key[0] = _sp10_digest(identity.repr(repr(machine).encode(), repr(node).encode(), available,
                                       repr(version).encode(), str(runtime).encode(), str(user).encode()))
    return parent


def _sp10_cache_key(path, user, runtime, module):
    return _sp10_identity(path, user, runtime, module, NULL)


def _sp10_cache_path(key):
    cdef SP10Key native = _sp10_digest(repr(key).encode("utf-8"))
    return _sp10_os.fsdecode(native.path()), native.digest.decode("ascii")


cdef int _sp10_decode(void* context, const string& data, const string& digest,
                      string& width) noexcept with gil:
    # ABI 1 accepts Python's JSON extensions and int() coercions for old records.
    try:
        record = _sp10_json.loads(data.decode("utf-8"))
        if record.pop("_key", None) != digest.decode("ascii"):
            return 0
        threads, cap = int(record["threads"]), int(record["cap"])
        width = _p8_integer(threads)
        if not sp10_valid_width(width, _p8_integer(cap)):
            return 0
        return 1
    except (ValueError, TypeError, KeyError):
        return 0
    except BaseException as exc:
        (<list>context).append(exc)
        return -1


def _sp10_lookup(key, bint disk_only):
    if not disk_only:
        hash(key)
    cdef SP10Key native = _sp10_digest(repr(key).encode("utf-8"))
    cdef list errors = []
    cdef void* ctx = <void*>errors
    cdef shared_ptr[SP10Record] result
    cdef cppbool refused = False
    with nogil:
        result = _sp10_state.cache.cached(native, disk_only, _sp10_decode, ctx, refused)
    if errors:
        raise errors[0]
    if result:
        return _sp11_export(result)


def _sp10_write_record(key, result):
    cdef SP10Key native = _sp10_digest(repr(key).encode("utf-8"))
    cdef string data
    try:
        data = _sp10_json.dumps(dict(result, _key=native.digest.decode("ascii")), sort_keys=True).encode()
    except (ValueError, TypeError):
        return
    with nogil:
        _sp10_state.cache.write_cache(native, data)


def _sp10_clear_cache(bint memory_only=False):
    cdef string directory
    if memory_only:
        with nogil:
            _sp10_state.cache.clear_memory()
    else:
        directory = _sp10_os.fsencode(_sp10_tempfile.gettempdir())
        with nogil:
            _sp10_state.cache.clear_cache(directory)


def _sp10_private_file(mode, owner):
    return bool(sp10_private(mode, owner, _sp10_os.getuid()))
