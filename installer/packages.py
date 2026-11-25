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
"""System packages for a build: what the package manager offers, which to take.

Routes ``system`` and ``commands`` of ``install.sh`` build the engine with the
distribution's own compiler and Python. This module answers, from the
package manager's own metadata, which packages give the NEWEST C++ compiler
(GCC 11 or newer: C++20) and the NEWEST Python 3.10-3.14 with its headers and
venv, from the sources the user allows:

* ``enabled`` -- the repositories already enabled here;
* ``official`` -- plus the distribution's official optional repositories
  (Ubuntu's universe; the RHEL family's CRB and EPEL);
* ``thirdparty`` -- plus third-party repositories (Ubuntu's deadsnakes and
  ubuntu-toolchain-r PPAs, Debian's backports).

Two families: apt (Debian, Ubuntu) and dnf / yum (Fedora, RHEL, AlmaLinux,
Rocky, CentOS Stream, Oracle Linux). The metadata is read without root:
``apt-cache policy`` on the system's lists (a repository not enabled yet is
read into a private folder: ``apt-get update`` with its own lists, as a
normal user) and ``dnf repoquery`` (with ``--enablerepo`` /
``--repofrompath`` for a repository not enabled yet). When the metadata
cannot be read, the answer says so instead of guessing.
"""

import os
import re
import shlex
import shutil
import tempfile

SOURCES = ("enabled", "official", "thirdparty")
SOURCE_TITLES = {
    "enabled": "the repositories already enabled here",
    "official": "plus the distribution's official optional repositories",
    "thirdparty": "plus third-party repositories",
}
GCC_FLOOR = 11
PYTHON_MINORS = (14, 13, 12, 11, 10)

#: Seconds a metadata download may take before it is abandoned.
METADATA_TIMEOUT = 600

_APT_QUERY = (r"^g\+\+(-[0-9]+)?$", r"^python3\.1[0-4](-dev|-venv)?$",
              r"^zlib1g-dev$", r"^ocl-icd-libopencl1$")
_DNF_QUERY = ("gcc-c++", "gcc-toolset-*-gcc-c++", "python3", "python3-devel",
              "python3.1[0-4]", "python3.1[0-4]-devel", "zlib-devel",
              "zlib-ng-compat-devel", "ocl-icd")
_EL_IDS = ("rhel", "centos", "almalinux", "rocky", "ol", "fedora")


def distro(facts, system):
    """The distribution as the package plan sees it.

    Parameters
    ----------
    facts : dict
        ``hwdetect.detect`` output.
    system : hwdetect.System
        The machine (its repository files are read).

    Returns
    -------
    dict
        ``family`` (``apt``, ``dnf`` or None), ``id``, ``major`` (int or
        None), ``codename``, ``el`` (True for the RHEL family),
        ``ubi`` (a Red Hat Universal Base Image: no subscription),
        ``manager`` (the command: ``apt-get``, ``dnf`` or ``yum``).
    """
    osf = facts["os"]
    ids = [osf["id"]] + osf.get("like", "").split()
    major = re.match(r"(\d+)", osf.get("version", ""))
    manager = facts["build"]["package_manager"]
    family = "apt" if manager == "apt" else \
        "dnf" if manager in ("dnf", "yum") else None
    return {"family": family, "id": osf["id"],
            "major": int(major.group(1)) if major else None,
            "codename": osf.get("codename", ""),
            "ubuntu": "ubuntu" in ids[:1],
            "el": family == "dnf" and osf["id"] != "fedora"
            and any(i in _EL_IDS for i in ids),
            "ubi": system.exists("/etc/yum.repos.d/ubi.repo"),
            "manager": {"apt": "apt-get"}.get(manager, manager or "")}


def _apt_sources_text(system):
    """Every apt source definition on the machine, as one text.

    Parameters
    ----------
    system : hwdetect.System
        The machine.

    Returns
    -------
    str
        ``sources.list`` and every file under ``sources.list.d``.
    """
    names = ["/etc/apt/sources.list"] + system.glob(
        "/etc/apt/sources.list.d/*")
    return "\n".join(system.read(n) or "" for n in names)


def _crb_id(dist):
    """The CRB (CodeReady Builder) repository id of a RHEL-family system.

    Parameters
    ----------
    dist : dict
        ``distro`` output.

    Returns
    -------
    str or None
        The repository id, None where there is none to enable.
    """
    if dist["ubi"]:
        return None
    if dist["id"] == "ol":
        return "ol%d_codeready_builder" % dist["major"]
    if dist["id"] in ("almalinux", "rocky") and dist["major"] == 8:
        return "powertools"
    if dist["id"] in ("almalinux", "rocky", "centos"):
        return "crb"
    return None


def extra_repositories(dist, sources, system):
    """The repositories a source level adds to those enabled here.

    Parameters
    ----------
    dist : dict
        ``distro`` output.
    sources : str
        One of ``SOURCES``.
    system : hwdetect.System
        The machine (to see what is enabled already).

    Returns
    -------
    list of dict
        ``name``, ``commands`` (run as root to enable it), ``undo`` (the
        command that disables it again), ``apt_line``
        (an apt source line for a private metadata query) or ``dnf_args``
        (``dnf repoquery`` arguments that show it without enabling it).
    """
    level = SOURCES.index(sources)
    out = []
    if level == 0 or not dist["family"]:
        return out
    if dist["family"] == "apt":
        text = _apt_sources_text(system)
        tools = "apt-get install -y --no-install-recommends " \
            "software-properties-common"
        if dist["ubuntu"] and not re.search(r"\buniverse\b", text):
            out.append({"name": "Ubuntu universe",
                        "commands": [tools, "add-apt-repository -y universe"],
                        "undo": "add-apt-repository -y --remove universe",
                        "apt_line": "deb http://archive.ubuntu.com/ubuntu %s "
                        "universe" % dist["codename"]})
        if level >= 2 and dist["ubuntu"]:
            for ppa, what in (("deadsnakes/ppa", "Python versions"),
                              ("ubuntu-toolchain-r/test", "GCC versions")):
                if "launchpadcontent.net/" + ppa in text \
                        or "ppa.launchpad.net/" + ppa in text:
                    continue
                out.append({"name": "PPA %s (%s)" % (ppa, what),
                            "commands": [tools, "add-apt-repository -y "
                                         "ppa:" + ppa],
                            "undo": "add-apt-repository -y --remove ppa:"
                            + ppa,
                            "apt_line": "deb [trusted=yes] https://"
                            "ppa.launchpadcontent.net/%s/ubuntu %s main"
                            % (ppa, dist["codename"])})
        if level >= 2 and not dist["ubuntu"] and dist["codename"] \
                and "%s-backports" % dist["codename"] not in text:
            # The mirror this system already uses for its release: a release
            # past its support lives on archive.debian.org, backports too.
            mirror = re.search(r"(https?://\S+?/debian)/?\s+%s\b"
                               % re.escape(dist["codename"]), text) \
                or re.search(r"URIs:\s*(https?://\S+?/debian)/?\s*$", text,
                             re.M)
            line = "deb %s %s-backports main" % (
                mirror.group(1) if mirror else "http://deb.debian.org/debian",
                dist["codename"])
            out.append({"name": "Debian %s-backports" % dist["codename"],
                        "commands": ["sh -c " + shlex.quote(
                            "echo '%s' > /etc/apt/sources.list.d/"
                            "davinci-backports.list" % line)],
                        "undo": "rm -f /etc/apt/sources.list.d/"
                        "davinci-backports.list",
                        "apt_line": line.replace("deb ", "deb [trusted=yes] ",
                                                 1)})
        return out
    if not dist["el"]:
        return out
    crb = _crb_id(dist)
    manager = dist["manager"]
    if crb and not _dnf_repo_enabled(system, crb):
        out.append({"name": "CRB (%s)" % crb,
                    "commands": ["%s install -y dnf-plugins-core" % manager,
                                 "%s config-manager --set-enabled %s"
                                 % (manager, crb)],
                    "undo": "%s config-manager --set-disabled %s"
                    % (manager, crb),
                    "dnf_args": ["--enablerepo=" + crb]})
    if not system.glob("/etc/yum.repos.d/epel*.repo"):
        if dist["id"] == "ol":
            package = "oracle-epel-release-el%d" % dist["major"]
        elif dist["id"] in ("almalinux", "rocky", "centos"):
            package = "epel-release"
        else:
            package = "https://dl.fedoraproject.org/pub/epel/epel-release-" \
                "latest-%d.noarch.rpm" % dist["major"]
        url = "https://dl.fedoraproject.org/pub/epel/%d/Everything/x86_64/" \
            % dist["major"]
        out.append({"name": "EPEL %d" % dist["major"],
                    "commands": ["%s install -y %s" % (manager, package)],
                    "undo": "%s remove -y %s" % (
                        manager, package if not package.startswith("http")
                        else "epel-release"),
                    "dnf_args": ["--repofrompath=davinci-epel," + url,
                                 "--setopt=davinci-epel.gpgcheck=0"]})
    return out


def _dnf_repo_enabled(system, repo):
    """Whether a dnf repository id is defined and enabled.

    Parameters
    ----------
    system : hwdetect.System
        The machine.
    repo : str
        The repository id.

    Returns
    -------
    bool
        True when a ``[repo]`` section says ``enabled=1``.
    """
    for name in system.glob("/etc/yum.repos.d/*.repo"):
        text = system.read(name) or ""
        match = re.search(r"^\[%s\]\s*$(.*?)(?=^\[|\Z)" % re.escape(repo),
                          text, re.M | re.S)
        if match and re.search(r"^\s*enabled\s*=\s*1", match.group(1), re.M):
            return True
    return False


def apt_lists_present(system):
    """Whether apt has package lists (``apt-get update`` ran here).

    Parameters
    ----------
    system : hwdetect.System
        The machine.

    Returns
    -------
    bool
        True when any ``*_Packages`` list exists.
    """
    return bool(system.glob("/var/lib/apt/lists/*_Packages*"))


def parse_apt_policy(text):
    """Package -> installed / candidate version and origin, from apt-cache.

    Parameters
    ----------
    text : str
        ``apt-cache policy`` output (C locale).

    Returns
    -------
    dict
        Name -> ``{"installed", "candidate", "origin"}`` (versions None
        when ``(none)``).
    """
    out, name, entry, want = {}, None, None, None
    for line in (text or "").splitlines():
        head = re.match(r"^(\S+):$", line)
        if head:
            name = head.group(1)
            entry = out[name] = {"installed": None, "candidate": None,
                                 "origin": ""}
            want = None
            continue
        if entry is None:
            continue
        field = re.match(r"^\s+(Installed|Candidate):\s*(\S+)", line)
        if field:
            value = None if field.group(2) == "(none)" else field.group(2)
            entry[field.group(1).lower()] = value
            continue
        version = re.match(r"^\s+(?:\*\*\*\s+)?(\S+)\s+-?\d+$", line)
        if version:
            want = version.group(1) == entry["candidate"]
            continue
        origin = re.match(r"^\s+-?\d+\s+(\S+)\s+(\S+)", line)
        if origin and want and not entry["origin"]:
            source = origin.group(1)
            entry["origin"] = "installed" if source == "/var/lib/dpkg/status" \
                else re.sub(r"^https?://", "", source).rstrip("/") + " " \
                + origin.group(2)
    return out


def parse_dnf_query(text, installed_text=""):
    """Package -> newest available / installed version, from dnf and rpm.

    Parameters
    ----------
    text : str
        ``dnf repoquery --qf '%{name}|%{version}|%{repoid}\\n'`` output.
    installed_text : str
        ``rpm -qa --qf '%{NAME}|%{VERSION}\\n'`` output.

    Returns
    -------
    dict
        Name -> ``{"installed", "candidate", "origin"}``.
    """
    out = {}
    for line in (text or "").splitlines():
        parts = line.strip().split("|")
        if len(parts) < 3 or not parts[0]:
            continue
        name, version, repo = parts[0], parts[1], parts[2]
        entry = out.setdefault(name, {"installed": None, "candidate": None,
                                      "origin": ""})
        if repo in ("@System", "installed", "@commandline"):
            continue
        if _newer(version, entry["candidate"]):
            entry["candidate"], entry["origin"] = version, repo
    wanted = re.compile(r"^(gcc-c\+\+|gcc-toolset-\d+-gcc-c\+\+|python3(\.1\d)?"
                        r"(-devel)?|zlib(-ng-compat)?-devel|ocl-icd)$")
    for line in (installed_text or "").splitlines():
        parts = line.strip().split("|")
        if len(parts) >= 2 and wanted.match(parts[0]):
            entry = out.setdefault(parts[0], {"installed": None,
                                              "candidate": None,
                                              "origin": "installed"})
            entry["installed"] = parts[1]
    return out


def _newer(version, other):
    """Whether one dotted version is newer than another (None is oldest).

    Parameters
    ----------
    version, other : str or None
        Versions such as ``14.2.1`` or ``4:13.2.0-7ubuntu1``.

    Returns
    -------
    bool
        True when ``version`` is newer.
    """
    def key(text):
        text = re.sub(r"^\d+:", "", text or "")
        return tuple(int(p) for p in re.findall(r"\d+", text)[:4])
    return other is None or key(version) > key(other)


def _snapshot(version):
    """Whether a package version is a compiler development snapshot.

    Parameters
    ----------
    version : str or None
        A package version (``16-20260322-1ubuntu1``, ``14.2.0-4``).

    Returns
    -------
    bool
        True for ``<major>-<yyyymmdd>`` versions.
    """
    return bool(re.match(r"(?:\d+:)?\d+-20\d{6}", version or ""))


def _major(version):
    """The first number of a package version (``4:13.2.0-7`` -> 13).

    Parameters
    ----------
    version : str or None
        The version.

    Returns
    -------
    int or None
        The major number.
    """
    match = re.match(r"(?:\d+:)?(\d+)", version or "")
    return int(match.group(1)) if match else None


def _minor_python(version):
    """``3.12.3-1`` -> 12; None when it is not a 3.x version.

    Parameters
    ----------
    version : str or None
        A Python package version.

    Returns
    -------
    int or None
        The minor number.
    """
    match = re.match(r"(?:\d+:)?3\.(\d+)", version or "")
    return int(match.group(1)) if match else None


def read_metadata(system, dist, extras, workdir=None):
    """What the allowed sources offer, from the package manager's metadata.

    Parameters
    ----------
    system : hwdetect.System
        The machine.
    dist : dict
        ``distro`` output.
    extras : list of dict
        ``extra_repositories`` output: read without enabling them.
    workdir : str or None
        Where a private apt metadata folder may be made (deleted after).

    Returns
    -------
    dict
        ``packages`` (name -> installed / candidate / origin), ``known``
        (False when the metadata could not be read), ``notes`` (what could
        not be known, and why).
    """
    if dist["family"] == "apt":
        return _apt_metadata(system, extras, workdir)
    if dist["family"] == "dnf":
        return _dnf_metadata(system, dist, extras)
    return {"packages": {}, "known": False,
            "notes": ["no apt or dnf here: routes system and commands "
                      "support the apt and dnf families"]}


def _apt_metadata(system, extras, workdir):
    """``read_metadata`` for apt.

    Parameters
    ----------
    system : hwdetect.System
        The machine.
    extras : list of dict
        Repositories not enabled yet, with their ``apt_line``.
    workdir : str or None
        Parent folder of the private lists.

    Returns
    -------
    dict
        As ``read_metadata``.
    """
    notes = []
    if not apt_lists_present(system):
        return {"packages": {}, "known": False,
                "notes": ["apt has no package lists here (apt-get update has "
                          "not run): the newest versions are not known until "
                          "it runs"]}
    packages = parse_apt_policy(system.run(
        ["apt-cache", "policy"] + list(_APT_QUERY)))
    unread = []
    readable = [e for e in extras if e.get("apt_line")]
    if readable:
        private, failed = _private_apt_policy(
            system, [e["apt_line"] for e in readable], workdir)
        if failed:
            names = [e["name"] for e, line in zip(
                readable, [e["apt_line"] for e in readable])
                if line in failed or failed == ["*"]]
            notes.append("could not read %s without enabling them (no "
                         "package list came back): their packages are not "
                         "counted" % ", ".join(names))
            unread = names
        for name, entry in (private or {}).items():
            mine = packages.setdefault(name, dict(entry))
            if entry["candidate"] and _newer(entry["candidate"],
                                             mine["candidate"]):
                mine["candidate"], mine["origin"] = entry["candidate"], \
                    entry["origin"]
    return {"packages": packages, "known": True, "notes": notes,
            "unread": unread}


def _private_apt_policy(system, lines, workdir):
    """``apt-cache policy`` over extra sources only, in a private folder.

    ``apt-get update`` runs as the current user with its own lists, cache
    and source list (no lock, no sandbox user): nothing of the system's apt
    state is read or written but its configuration and keys.

    Parameters
    ----------
    system : hwdetect.System
        The machine.
    lines : list of str
        apt source lines (``deb [trusted=yes] ...``: read, never installed
        from).
    workdir : str or None
        Parent folder.

    Returns
    -------
    tuple
        (parsed policy or None, the source lines that gave no package list;
        ``["*"]`` when none could be tried).
    """
    if system.fake:
        text = system.read("/_commands/apt-cache@private")
        return (parse_apt_policy(text), []) if text is not None else \
            (None, ["*"])
    base = tempfile.mkdtemp(prefix="davinci-apt.", dir=workdir)
    try:
        for sub in ("lists/partial", "cache/archives/partial", "parts"):
            os.makedirs(os.path.join(base, sub))
        with open(os.path.join(base, "parts", "davinci.list"), "w") as handle:
            handle.write("\n".join(lines) + "\n")
        user = system.run(["id", "-un"]) or "root"
        options = ["-o", "Dir::State::Lists=" + os.path.join(base, "lists"),
                   "-o", "Dir::Cache=" + os.path.join(base, "cache"),
                   "-o", "Dir::Etc::SourceList=/dev/null",
                   "-o", "Dir::Etc::SourceParts=" + os.path.join(base,
                                                                 "parts"),
                   "-o", "Acquire::Languages=none",
                   "-o", "Debug::NoLocking=1",
                   "-o", "APT::Sandbox::User=" + user,
                   "-o", "Acquire::Retries=1",
                   "-o", "Acquire::http::Timeout=30",
                   "-o", "Acquire::https::Timeout=30"]
        # apt-get update exits 0 when a source cannot be fetched (a warning):
        # each source counts only when its package list arrived.
        system.run(["apt-get"] + options + ["-q", "update"],
                   timeout=METADATA_TIMEOUT)
        got = os.listdir(os.path.join(base, "lists"))
        failed = [line for line in lines
                  if not any(name.startswith(_list_prefix(line))
                             and name.endswith("_Packages") for name in got)]
        if len(failed) == len(lines):
            return None, failed
        text = system.run(["apt-cache"] + options + ["policy"]
                          + list(_APT_QUERY))
        return parse_apt_policy(text), failed
    finally:
        shutil.rmtree(base, ignore_errors=True)


def _list_prefix(line):
    """The file-name prefix apt gives the package list of a source line.

    Parameters
    ----------
    line : str
        ``deb [options] https://host/path suite component``.

    Returns
    -------
    str
        ``host_path_dists_suite`` (apt's list file naming).
    """
    words = [w for w in re.sub(r"\[[^]]*\]", "", line).split()[1:]]
    uri = re.sub(r"^\w+://", "", words[0]).rstrip("/")
    return uri.replace("/", "_") + "_dists_" + words[1]


def _dnf_metadata(system, dist, extras):
    """``read_metadata`` for dnf / yum.

    Parameters
    ----------
    system : hwdetect.System
        The machine.
    dist : dict
        ``distro`` output.
    extras : list of dict
        Repositories not enabled yet, with their ``dnf_args``.

    Returns
    -------
    dict
        As ``read_metadata``.
    """
    args = [dist["manager"], "repoquery", "--quiet",
            "--qf", "%{name}|%{version}|%{repoid}\n"]
    for extra in extras:
        args += extra.get("dnf_args", [])
    text = system.run(args + list(_DNF_QUERY), timeout=METADATA_TIMEOUT)
    installed = system.run(["rpm", "-qa", "--qf", "%{NAME}|%{VERSION}\n"])
    if text is None and extras:
        # A repository given by URL that cannot be reached fails the whole
        # query: read the enabled ones alone, and say so.
        text = system.run(args[:5] + list(_DNF_QUERY),
                          timeout=METADATA_TIMEOUT)
        if text is not None:
            return {"packages": parse_dnf_query(text, installed), "known": True,
                    "notes": ["could not read %s without enabling them: their "
                              "packages are not counted"
                              % ", ".join(e["name"] for e in extras)],
                    "unread": [e["name"] for e in extras]}
    if text is None:
        return {"packages": parse_dnf_query("", installed), "known": False,
                "notes": ["%s repoquery failed (no network to the "
                          "repositories?): the newest versions are not known"
                          % dist["manager"]]}
    return {"packages": parse_dnf_query(text, installed), "known": True,
            "notes": []}


def _available(packages, name):
    """The version of a package that an install would give, or None.

    Parameters
    ----------
    packages : dict
        ``read_metadata`` packages.
    name : str
        The package.

    Returns
    -------
    str or None
        The candidate (newest offered) or else the installed version.
    """
    entry = packages.get(name) or {}
    return entry.get("candidate") or entry.get("installed")


def choose(dist, metadata):
    """The newest compiler and Python the sources offer, as packages.

    Parameters
    ----------
    dist : dict
        ``distro`` output.
    metadata : dict
        ``read_metadata`` output.

    Returns
    -------
    dict
        ``compiler`` (``packages``, ``cc``, ``cxx``, ``enable`` (a
        toolset's enable script or ""), ``major``, ``version``,
        ``origin``) or None; ``python`` (``packages``, ``version`` (3.X),
        ``exe``, ``origin``) or None; ``zlib`` (packages); ``newest_gcc`` /
        ``newest_python`` (the newest seen, even below the floor);
        ``problems``.
    """
    packages = metadata["packages"]
    compilers = []
    for name in packages:
        version = _available(packages, name)
        if not version:
            continue
        if dist["family"] == "apt":
            match = re.match(r"^g\+\+(?:-(\d+))?$", name)
            if match:
                major = int(match.group(1)) if match.group(1) \
                    else _major(version)
                suffix = "-%s" % match.group(1) if match.group(1) else ""
                compilers.append({"major": major, "packages": [name],
                                  "cc": "gcc" + suffix, "cxx": "g++" + suffix,
                                  "enable": "", "plain": not suffix})
        else:
            match = re.match(r"^gcc-toolset-(\d+)-gcc-c\+\+$", name)
            if match:
                major = int(match.group(1))
                compilers.append({"major": major, "packages": [name],
                                  "cc": "gcc", "cxx": "g++", "plain": False,
                                  "enable": "/opt/rh/gcc-toolset-%d/enable"
                                  % major})
            elif name == "gcc-c++":
                compilers.append({"major": _major(version), "packages": [name],
                                  "cc": "gcc", "cxx": "g++", "enable": "",
                                  "plain": True})
        if compilers and compilers[-1]["packages"] == [name]:
            compilers[-1].update(version=version,
                                 origin=(packages[name] or {}).get("origin"),
                                 installed=bool(packages[name].get("installed"))
                                 and packages[name].get("installed")
                                 == version)
    compilers.sort(key=lambda c: (c["major"] or 0, c["plain"]), reverse=True)
    offered = pythons(dist, packages)
    # A development snapshot (Ubuntu's "16-20260322-1ubuntu1") is newer than
    # every release but not released: the newest RELEASED compiler is taken,
    # a snapshot only when nothing else reaches the floor.
    usable = [c for c in compilers if (c["major"] or 0) >= GCC_FLOOR]
    released = [c for c in usable if not _snapshot(c.get("version"))]
    compiler = (released or usable or [None])[0]
    python = offered[0] if offered else None
    zlib = ["zlib1g-dev"] if dist["family"] == "apt" else ["zlib-devel"]
    if dist["family"] == "dnf" and not _available(packages, "zlib-devel") \
            and _available(packages, "zlib-ng-compat-devel"):
        # Fedora 40+: zlib-devel is only a name zlib-ng-compat-devel provides;
        # the real package is what an install would put there and what rpm
        # lists as installed.
        zlib = ["zlib-ng-compat-devel"]
    problems = []
    newest_gcc = compilers[0] if compilers else None
    if metadata["known"] and compiler is None:
        problems.append("no C++20 compiler (GCC %d or newer) in these sources"
                        "%s" % (GCC_FLOOR, ": the newest is %s %s" % (
                            newest_gcc["packages"][0], newest_gcc["version"])
                            if newest_gcc else ""))
    if metadata["known"] and python is None:
        problems.append("no Python 3.10-3.14 with its headers%s in these "
                        "sources" % (" and venv" if dist["family"] == "apt"
                                     else ""))
    return {"compiler": compiler, "python": python, "zlib": zlib,
            "newest_gcc": newest_gcc, "problems": problems}


def pythons(dist, packages):
    """Every Python 3.10-3.14 the sources offer whole, newest first.

    Parameters
    ----------
    dist : dict
        ``distro`` output.
    packages : dict
        ``read_metadata`` packages.

    Returns
    -------
    list of dict
        ``packages``, ``version``, ``exe``, ``origin``.
    """
    out = []
    for minor in PYTHON_MINORS:
        base = "python3.%d" % minor
        if dist["family"] == "apt":
            names = [base, base + "-dev", base + "-venv"]
        else:
            names = [base, base + "-devel"]
            default = _minor_python(_available(packages, "python3"))
            if not all(_available(packages, n) for n in names) \
                    and default == minor:
                names = ["python3", "python3-devel"]
        if all(_available(packages, n) for n in names):
            out.append({"packages": names, "version": "3.%d" % minor,
                        "exe": "python3.%d" % minor,
                        "full": _available(packages, names[0]),
                        "origin": (packages.get(names[0]) or {}).get(
                            "origin", ""),
                        "installed": all(
                            (packages.get(n) or {}).get("installed")
                            for n in names)})
    return out


def missing(packages, metadata):
    """The packages of a plan that are not installed.

    Parameters
    ----------
    packages : list of str
        The plan's packages.
    metadata : dict
        ``read_metadata`` output.

    Returns
    -------
    list of str
        Those with no installed version.
    """
    known = metadata["packages"]
    return [p for p in packages if not (known.get(p) or {}).get("installed")]


def install_command(dist, packages):
    """The command that installs packages (run as root).

    Parameters
    ----------
    dist : dict
        ``distro`` output.
    packages : list of str
        The packages.

    Returns
    -------
    str
        The command line.
    """
    if dist["family"] == "apt":
        return "apt-get install -y --no-install-recommends " + " ".join(
            packages)
    return "%s install -y %s" % (dist["manager"], " ".join(packages))


def refresh_command(dist):
    """The command that refreshes the package metadata (run as root).

    Parameters
    ----------
    dist : dict
        ``distro`` output.

    Returns
    -------
    str
        The command line.
    """
    return "apt-get update" if dist["family"] == "apt" else \
        "%s makecache" % dist["manager"]
