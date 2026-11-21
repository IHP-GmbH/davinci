# IHP OpenMPW layout downloader

`testing/performance/download_ihp_layouts.py` downloads the final GDS layout files from the
configured IHP OpenMPW tapeout repositories without cloning the complete
repositories. It extracts compressed layouts and creates a CSV file recording
the source of every output file.

## Requirements

- Python 3.10 or newer
- Internet access to GitHub
- Enough free space for the downloaded and extracted layouts

The listed repositories are public, so a GitHub token is not required. The
script uses only the Python standard library for normal GDS, gzip, bzip2, xz,
ZIP, split ZIP, and tar archives.

The following commands are needed only when those archive formats are found:

- `zstd` for `.zst` or `.zstd`
- `7z` or `7zz` for `.7z` or `.rar`
- `unzip` as a fallback for unusual ZIP archives

## Download one repository

Run this command from the project root:

```bash
python3 testing/performance/download_ihp_layouts.py \
  --output-dir ~/layouts \
  --repo TO_Sep2025
```

The result will be written to:

```text
~/layouts/TO_Sep2025_gds/
├── example_layout.gds
├── another_layout.gds
└── TO_Sep2025_gds_listing.csv
```

If `--repo` is omitted, the script safely defaults to `TO_Sep2025`:

```bash
python3 testing/performance/download_ihp_layouts.py \
  --output-dir ~/layouts
```

## Inspect files without downloading

Use `--dry-run` to query GitHub and display the discovered artifacts without
creating an output directory or downloading GDS data:

```bash
python3 testing/performance/download_ihp_layouts.py \
  --output-dir ~/layouts \
  --repo TO_Sep2025 \
  --dry-run
```

## Download all configured repositories

```bash
python3 testing/performance/download_ihp_layouts.py \
  --output-dir ~/layouts \
  --all
```

This processes:

- `TO_Sep2025`
- `TO_May2025`
- `TO_Nov2024`
- `TO_Dec2024`
- `TO_Apr2025`
- `TO_July2025`
- `TO_May2024`

Each repository receives its own `<repository>_gds` directory beneath the
directory supplied to `--output-dir`.

## Download selected repositories

Repeat `--repo` to download more than one repository without running the full
list:

```bash
python3 testing/performance/download_ihp_layouts.py \
  --output-dir ~/layouts \
  --repo TO_May2025 \
  --repo TO_Dec2024
```

## Optional GitHub token

A token is normally unnecessary. If GitHub rate-limits repeated API queries,
set either `GITHUB_TOKEN` or `GH_TOKEN` before starting the script:

```bash
export GITHUB_TOKEN="your_token"
python3 testing/performance/download_ihp_layouts.py \
  --output-dir ~/layouts \
  --all
```

Do not put the token directly in the script or commit it to the repository.

## Resume and rerun behavior

- A layout recorded in the CSV is skipped when its output file still exists with the
  recorded size.
- Interrupted downloads are retained under a hidden `.download_cache`
  directory and resumed on the next run.
- Archives are removed from the cache after successful extraction.
- Within one repository output directory, an incoming layout with the same filename and
  identical bytes reuses the stored file. Different filenames or repository directories
  are not deduplicated against each other.
- Different layouts with the same filename receive a source-directory prefix.
- A failure in one artifact is reported while the remaining artifacts continue.
  The command exits with a nonzero status if any artifact failed.

## Layout discovery order

For each submitted design, the script searches these locations in order:

1. `design_data/gds/`
2. `gds/`
3. Files directly under `design_data/`
4. `design_data/klayout/`

It selects files directly inside the preferred location. If no direct layout
artifact exists, it searches below that location recursively. This supports
repositories that place the final layout in a directory such as `Zipped_gds/`
while avoiding intermediate layout files when a final GDS directory is present.

## Command help

```bash
python3 testing/performance/download_ihp_layouts.py --help
```
