# Installing Davinci with `install.sh`

```mermaid
flowchart LR
    A["release bundle<br/>or git clone"] --> B["./install.sh"]
    B --> C{"detects the machine<br/>and plans"}
    C --> D["one environment<br/>~/davinci"]
    D --> E["./install_pdk.sh &lt;deck&gt;<br/>(optional)"]
    E --> F["davinci-drc-ihp<br/>davinci-drc-gf180"]
```

`install.sh` puts **Davinci** — the engine, NumPy — into **one environment**
chosen for the machine. No root unless you ask for system packages. `install_pdk.sh` adds a
rule deck. To build by hand instead: [BUILDING.md](BUILDING.md).

| | route 1: release bundle | route 2: repository |
|---|---|---|
| **you have** | `davinci-1.3.1-linux-x86_64.tar.gz` | `git clone https://github.com/IHP-GmbH/davinci.git` |
| **compiler** | none (prebuilt wheels, Python 3.10-3.14) | built from source (two C++ extensions and a tool; the build time depends on the CPUs and was not measured for 1.3.1); the compilers come from conda-forge, or the package manager in root mode |
| **holds** | the wheels, `install.sh`, `install_pdk.sh`, `installer/`, this guide, `examples/`; no rule deck | the whole source tree |

**What you need:** Linux x86-64 (the prebuilt wheel needs glibc 2.28+: RHEL / Alma / Rocky 8+,
Debian 10+, Ubuntu 20.04+; older systems take route 2); network access to conda-forge and the
micromamba releases, and PyPI; `curl` or `wget`.

## Install

```bash
# route 1
tar xf davinci-1.3.1-linux-x86_64.tar.gz && cd davinci-1.3.1
./install.sh --report        # optional: what this machine has, and what it would get
./install.sh                 # install into ~/davinci

# route 2
git clone https://github.com/IHP-GmbH/davinci.git && cd davinci
./install.sh                 # builds the engine, then installs into ~/davinci
```

In a terminal it asks about each optional run-time, then "Install now?"; without a terminal,
or with `--yes`, it asks nothing. It ends by importing the engine, running
`davinci-lyrdb2layout` and printing the machine probe. The source build runs one compiler
(about 1 GiB each) per GiB of available memory — a container's or control group's limit
counts — up to one per CPU; `DAVINCI_BUILD_JOBS=4 ./install.sh` sets the number.

## Add a rule deck (optional)

```bash
git clone https://github.com/mabrains/davinci_IHP_PDK.git ../davinci_IHP_PDK
./install_pdk.sh ../davinci_IHP_PDK        # adds the command davinci-drc-ihp
```

The GF180MCU deck is available on request: [open an issue](https://github.com/IHP-GmbH/davinci/issues/new) to ask for it. With its checkout,
`./install_pdk.sh ../davinci_gf180` adds the command `davinci-drc-gf180`.

| `install_pdk.sh` | |
|---|---|
| **takes** | one deck checkout with a `pyproject.toml` (deck releases 1.1.0 and newer have one) or one deck wheel per call, already on the machine: it does not fetch the deck (pip may still fetch the deck's build requirements for a checkout) |
| **does** | `pip install --no-deps` with the environment's Python; links the command beside Davinci's (root mode: `/usr/local/bin`); prints the deck's `--version` |
| **options** | `--prefix DIR` (default `~/davinci`, or `/opt/davinci` as root), `--link-bin DIR` / `--no-link`, `--dry-run`, `--help` |
| **refuses** | exit 2 when there is no Davinci environment at the prefix, or the checkout is not an installable deck; `install.sh --deck` points here |

## Then use it

```bash
source ~/davinci/activate    # puts ~/davinci/bin on PATH
davinci-drc-ihp --path=../davinci_IHP_PDK/testing/testcases/unit/metal1.gds --run_dir=drc_ihp
```

The whole IHP SG13G2 deck on one of its own test layouts: a `.lyrdb` report (open it in
KLayout's marker browser) and a log in `drc_ihp/`. A deck command takes the options of the
deck's `run_drc.py` and returns its exit status: **0** clean, **1** violations, **2** not a
verdict. `--version` prints the deck and engine versions.

## What it decides

| item | decision |
| --- | --- |
| environment | a conda-forge environment made with micromamba (the default; it can also hold the optional run-times), or `--env venv` with a system Python 3.10-3.14 |
| engine | the prebuilt `manylinux_2_28` wheel for the environment's Python; otherwise a source build |
| optional run-times | for a GPU with its driver: the OpenCL loader, which the GPU path uses |

Davinci runs on the CPU by default; the GPU run-time is **your choice** — you are asked, or pass
`--runtimes local|system|skip` (all) or `--runtime opencl=CHOICE` (one):

| choice | meaning |
| --- | --- |
| `local` | inside the Davinci environment, from conda-forge: no root |
| `system` | system-wide by the package manager: needs root; as a normal user the script prints the command for your administrator and continues |
| `skip` | not installed; the engine opens the library only if present, so the install works and that device is not used |

A run-time already on the machine is left alone. **Drivers are never installed**: a GPU
without its driver is reported with what to install.

<details>
<summary><b>User or root</b></summary>

```bash
./install.sh                                  # user mode: everything in ~/davinci, no root
./install.sh --prefix /scratch/me/davinci     # user mode, somewhere else
sudo ./install.sh --mode root                 # /opt/davinci; run-times from the package manager;
                                              # commands linked into /usr/local/bin
```

| | user mode | root mode |
|---|---|---|
| **default when** | the script runs as a normal user | the script runs as root (`--mode root` without root stops) |
| **environment** | `~/davinci` | `/opt/davinci` |
| **commands** | in the environment's `bin/` | linked into `/usr/local/bin` (`--link-bin DIR`, `--no-link`) |
| **outside the environment** | nothing | the system run-times you chose |
| **adding a deck** | `./install_pdk.sh ...` | `sudo ./install_pdk.sh ...` |

</details>

<details>
<summary><b>What it detects</b></summary>

The CPU and its x86-64 level, memory, the distribution and glibc, the Pythons, the C++
compiler, the package manager, every GPU on the PCI bus (integrated or discrete) with the
kernel driver bound to it, the NVIDIA driver version, and the OpenCL run-time a GPU run
uses (and its installed drivers). `--report`
prints all of it and the plan and changes nothing; `python3 installer/plan.py report` does the
same with only Python 3.6+. Without a Python, the installer fetches one first.

</details>

<details>
<summary><b>All options of <code>install.sh</code></b></summary>

| option | meaning |
| --- | --- |
| `--report` | print what the machine has and the plan; change nothing |
| `--dry-run` | print the plan and every command; run nothing |
| `--yes`, `-y` | no questions (scripts, CI), e.g. `--yes --runtimes skip` |
| `--mode user\|root` | see *User or root* |
| `--prefix DIR` | the environment (default `~/davinci`, or `/opt/davinci` in root mode) |
| `--env auto\|conda\|venv` | `auto` and `conda`: a micromamba environment; `venv`: a system Python 3.10-3.14 |
| `--python 3.10..3.14` | the environment's Python |
| `--runtimes local\|system\|skip`, `--runtime NAME=CHOICE` | the optional run-times |
| `--wheelhouse DIR` | where the prebuilt wheels are (default `./wheels` beside the script) |
| `--source DIR` | an engine checkout to build from (default: the script's folder when it is one) |
| `--link-bin DIR`, `--no-link` | where to link the commands (root default `/usr/local/bin`) |
| `--help` | the same list, from the script |

</details>

<details>
<summary><b>Again, and removing it</b></summary>

Running it again is safe: an existing environment is updated and what is installed is kept. A
successful install writes `install.log`, `install-plan.sh` (the decided variables) and
`activate` into the environment; `--report` and `--dry-run` write nothing; a failed install
keeps its log in a temporary folder and prints where. To remove Davinci and its decks, delete
the environment folder (`~/davinci`; in root mode `/opt/davinci` and the `davinci-*` links in
`/usr/local/bin`).

</details>

<details>
<summary><b>Containers</b></summary>

`installer/container/Dockerfile` and `installer/container/davinci.def` (Apptainer) build an
image from an unpacked bundle with the same `install.sh`:

```bash
docker build -f installer/container/Dockerfile -t davinci:1.3.1 .
docker run --rm davinci:1.3.1                 # prints the Davinci version
apptainer build davinci-1.3.1.sif installer/container/davinci.def
```

A rule deck goes into a derived image from its own checkout:

```dockerfile
FROM davinci:1.3.1
COPY davinci_IHP_PDK /tmp/deck
RUN /opt/davinci/bin/python -I -m pip install --no-deps /tmp/deck && rm -rf /tmp/deck
```

</details>

## Exit status

| | 0 | 1 | 2 |
|---|---|---|---|
| `install.sh` | installed, or the report / dry run is done | a step failed (the log is kept and its path printed) | the machine or the options cannot work (not Linux x86-64, no way to get Python, no wheel and no source) |
| `install_pdk.sh` | installed, or the dry run is done | a step failed | no Davinci environment there, or the options cannot work |
