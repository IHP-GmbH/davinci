# Installing Davinci

```bash
git clone https://github.com/IHP-GmbH/davinci.git && cd davinci
./install.sh
```

That is the whole procedure. In a terminal, `install.sh` shows what it found — the
distribution, the CPU, memory, and every GPU, NPU or other accelerator with its driver, and
whether this release computes on it — then asks how to install, shows the plan and asks
"Install now?". It ends by importing the engine and running `davinci-lyrdb2layout`.

To look first, without installing anything:

```bash
./install.sh --report      # the machine, its devices, and what each way below would install here
./install.sh --dry-run     # the same questions and the plan; nothing is installed
```

## The three ways

You choose one; there is no default.

| | what happens |
|---|---|
| **a) environment** | Everything goes into one folder, `~/davinci` (`~/davinci-env` when your clone is `~/davinci`): a [micromamba](https://mamba.readthedocs.io/) environment from conda-forge, the compiler included. No root. |
| **b) system** | Run `sudo ./install.sh`. It installs the distribution's packages — the newest compiler and Python its repositories offer — checks that they build what Davinci needs, and installs Davinci into `/opt/davinci`, its commands linked into `/usr/local/bin`. |
| **c) commands** | It prints the `sudo` commands for those packages. Run them, then run `./install.sh` again: it finds them and installs into `~/davinci`. |

For **b** and **c** it asks where the packages may come from: the repositories already
enabled; plus the distribution's official optional ones (for example CRB and EPEL on the
RHEL family); plus third-party ones (Ubuntu PPAs, Debian backports). When it finds a GPU
with its driver, it asks whether to add the OpenCL loader; way a always takes it into the
environment (from conda-forge), b and c from the package manager. A loader already on the
machine is used as it is.

Way **b** lists the repositories it would enable and asks before it touches them (`--yes`
enables them). If the packages it needs are still missing after that, it stops and prints
what it changed — repository files and packages — and the commands that undo it.

It may also propose two defaults for the engine, each applied only if you accept it: the
GPU off (`DAVINCI_GPU=off`) when the machine has no GPU with a compute driver, and a
temporary folder on disk (`TMPDIR`) when `/tmp` is in RAM. With `--yes` they are recorded in
`machine-profile.json` and not applied.

Davinci is built from source for **this machine's CPU** (`-march=native`). `--tune` asks for a
tuned build (this CPU by name, link-time optimisation; same answers). A release
bundle's prebuilt wheels run on any x86-64 CPU instead.

Without a terminal, or with `--yes`, nothing is asked: way **a**, with the enabled
repositories only. `--route system` or `--route commands` (or `b`, `c`) picks another way.

## Saving the answers

A `--dry-run` in a terminal offers to save your answers, and `--save-config FILE` saves
them on any run. Replay them later without questions:

```bash
./install.sh --dry-run --save-config ~/davinci.conf
./install.sh --yes --config ~/davinci.conf
```

The file holds `key = value` lines (`route`, `sources`, `opencl`, `prefix`, `python`,
`march`, `tune`, `link_bin`, and the engine defaults `engine_gpu = off|auto`,
`engine_tmp = FOLDER|default`) and the devices seen, as comments. The installer reads it; it never runs it.
Way **c** saves its answers in `~/.config/davinci/install.conf`, so the second run asks
nothing already answered.

## Then

```bash
source ~/davinci/activate              # the install's last lines name it; ~/davinci-env/activate if your clone is ~/davinci; way b: /opt/davinci/activate
```

A rule deck goes into the same environment. Install it with pip from its git tag:

```bash
python3 -m pip install "davinci-drc-ihp @ git+https://github.com/IHP-GmbH/davinci_IHP_PDK@v1.4.0"     # adds davinci-drc-ihp
```

The `davinci_IHP_PDK` repository is temporary: the deck will soon be part of
[IHP-Open-PDK](https://github.com/IHP-GmbH/IHP-Open-PDK), next to the KLayout and Magic decks.

The GF180MCU deck (`davinci-drc-gf180`) is available on request: [open an issue](https://github.com/IHP-GmbH/davinci/issues/new).

From a deck checkout, `install_pdk.sh` does the same and also links the deck's command where
`install.sh` linked Davinci's. With another folder (`--prefix`), give it the same `--prefix`, and
the same `--link-bin` if you chose one:

```bash
./install_pdk.sh ../davinci_IHP_PDK                    # adds davinci-drc-ihp
./install_pdk.sh --prefix /scratch/me/davinci ../davinci_IHP_PDK   # a custom folder
```

## What a run leaves behind

- **An install:** the environment folder holds `install.log`, `build.log` (a source
  build), `install-plan.sh`, `install.conf` (the answers), `activate` and
  `machine-profile.json` — the machine, its devices, every setting the install chose with
  the fact it came from, and what the engine itself picks on this machine (threads, memory
  budget, devices). Ways b and c also leave the packages they installed (and any
  repository you allowed them to add); way b and `--link-bin DIR` leave command links.
- **`--report` and `--dry-run`:** nothing. They work in a temporary folder that they
  remove. A dry run prints the package-manager and environment commands; the steps after
  them (the build, the links, the checks) are summarized in one line.
- **`--report` exits 0** even when it prints `PROBLEM` or `MISSING` lines: read them.
  An install or dry run whose plan cannot work stops with exit status 2.
- **To remove Davinci:** delete the environment folder. If commands were linked
  (`/usr/local/bin` in way b, or your `--link-bin` folder), remove the `davinci-*` links
  there that point into that folder.

A source build needs **at least 6 GiB of memory** — the machine's, or a container's limit. With
less, `install.sh` (and `--report`, `--dry-run`) stops before building, names the memory it
found, and suggests more memory or a release bundle's prebuilt wheels (exit status 2).

The source build runs several compilers at once: one per 1.5 GiB of available memory after
1 GiB kept free (a container's or control group's limit counts), at most one per CPU — an
estimate, not a measurement. `DAVINCI_BUILD_JOBS=4 ./install.sh` sets the number. `./install.sh --help`
lists every option.

<details>
<summary><b>Containers</b></summary>

`installer/container/Dockerfile` and `installer/container/davinci.def` (Apptainer) build an
image from an unpacked release bundle with the same `install.sh`. An image runs on other
machines, so they build generic (`--march generic`) when they build from source.

```bash
docker build -f installer/container/Dockerfile -t davinci:1.4.0 .
docker run --rm davinci:1.4.0                 # prints the Davinci version
apptainer build davinci-1.4.0.sif installer/container/davinci.def
```

</details>

## Exit status

| | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| `install.sh` | installed, or the report / dry run is done | a step failed (the log is kept and its path printed) | the machine or the options cannot work (for example, less than 6 GiB of memory for a source build) | way c printed the commands to run first |
| `install_pdk.sh` | installed, or the dry run is done | a step failed | no Davinci environment there, or the options cannot work | — |
