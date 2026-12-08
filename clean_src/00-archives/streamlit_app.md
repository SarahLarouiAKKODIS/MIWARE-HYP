# EnMAP preprocessing: from `main.py` to the Streamlit app

This document explains how the batch script [`main.py`](main.py) became the interactive
Streamlit application [`main_streamlit.py`](main_streamlit.py). It covers what stayed the same,
what changed, how the app is organised, and what to watch out for when using it.

## 1. Running the app

The dependencies are declared in the root `pyproject.toml` (`streamlit`, `rasterio`, `tifffile`,
`matplotlib`, `pandas`, …). From the repository root:

```bash
uv sync                                          # install dependencies
uv run streamlit run clean_src/00-archives/main_streamlit.py
```

Streamlit opens the app in the browser (by default at `http://localhost:8501`).

## 2. What the original script did

`main.py` is a batch script with no user interface:

1. It lists every `*.json` file in a hard-coded folder (`configs_dir`).
2. For each config, it runs the same 10 steps one after the other:

| # | Step | Function | Output |
|---|------|----------|--------|
| 0 | Input validity check | `check_input_raster_validity` | none |
| 1 | Band information (XML → CSV) | `recover_wavelet_band_info` | `enmap_bands_full.csv` |
| 2 | Rescaling to reflectance (÷ 10000) | `rescale_enmap_cube_simple` | `image_hyperspectrale_reflectance.tif` |
| 3 | Quality masks (cloud, haze, cirrus, shadow, snow, test flags) | `mask_enmap_hyperspectral_cube` | `image_hyperspectrale_clean.tif` |
| 4 | Crop to `Site_coords` (only if `crop` is true) | `crop_hyperspectral_tif` | `image_hyperspectrale_crop.tif` |
| 5 | RGB composite (650/560/480 nm) | `hyperspectral_to_rgb` | `image_hyperspectrale_rgb.tif` |
| 6 | Clean bands (drop edges and water-absorption ranges) | `clean_bands_enmap_from_csv` | `image_hyperspectrale_cleanbands.tif`, `enmap_clean_bands_full.csv` |
| 7 | Band QC | `analyze_rescaled_cube_with_wavelengths` | `band_qc_report.csv` |
| 8 | Water index (MNDWI) and mask | `compute_mndwi_and_water_mask` | `Water_indice_outputs/` |
| 9 | Vegetation indices and mask | `compute_vegetation_indices_wdi_vii` | `Vegetation_indice_outputs/` |
| 10 | Water + vegetation mask → mineral candidates | `apply_water_veg_mask` | `enmap_mineral_candidates.tif` |

All parameters (thresholds, output prefix `enmap_salsigne`, RGB wavelengths) were hard-coded, and
the only feedback was what the functions printed to the terminal.

## 3. What the Streamlit app keeps

- **The processing code is unchanged.** The app imports the same functions from `utils/`,
  `preprocessing/` and the `enmap_*` modules, in the same order, with the same fixed arguments
  (scale factor 10000, `drop_edges=(2, 2)`, excluded ranges `(1340–1460)` and `(1800–1960)` nm,
  QC limits `-0.1…1.5`, and so on).
- **The JSON config format is unchanged.** It still reads `Path_res`, `Path_data`, `xml_path`,
  `image_hyp`, the six mask files, `Site_coords` and `crop`.
- **The output file names and folders are unchanged**, so results from `main.py` and from the app
  can be used interchangeably.

## 4. What changed

### 4.1 One config at a time instead of a batch loop

`main.py` loops over every config in the folder. The app lists them in the sidebar and processes
**the selected config only**. The folder itself is now an editable text field (defaults to
`DEFAULT_CONFIGS_DIR`) instead of a constant in the code.

### 4.2 Hard-coded parameters became sidebar controls

| Parameter | In `main.py` | In the app |
|-----------|--------------|------------|
| Output prefix | `"enmap_salsigne"` | text field, default `enmap_salsigne` |
| Crop | `config["crop"]` | checkbox, pre-filled from the config; disabled if `Site_coords` is empty |
| MNDWI water threshold | `0.55` | number input, default `0.55` |
| NDVI vegetation threshold | `0.3` | number input, default `0.30` |
| RGB target wavelengths | `650 / 560 / 480` nm | three number inputs in an expander |
| Skip existing outputs | not available | checkbox, default on |

The sidebar also shows the raw JSON of the selected config.

### 4.3 The pipeline became a list of steps

The body of `main()` was split into three functions:

- **`output_paths(config, prefix)`** builds a dictionary of every output path in one place.
  It replaces the path variables (`image_hyperspectrale_clean`, `Water_results_dir`, …) that were
  scattered through `main.py`.
- **`build_steps(config, paths, params)`** wraps each step in a small function (`s0` … `s10`)
  and returns an ordered list of `(name, expected_output, function)`. The crop step is only added
  when crop is enabled. The cube passed to steps 5 and 6 is the cropped one or the clean one,
  as in `main.py`.
- **`run_pipeline(...)`** runs the list and handles everything around it:
  - a progress bar;
  - one collapsible status box per step, marked ✅ or ❌;
  - the text each function prints (`print`) is captured with `contextlib.redirect_stdout` and
    shown in the step's box instead of the terminal;
  - if a step raises an exception, the traceback is shown, the box opens, and the pipeline
    **stops** (later steps are not run);
  - if "Skip steps whose output already exists" is on and a step's output file is already there,
    the step is skipped (⏭️). Step 0 has no output file, so it always runs.

Some purely informational `print` calls of `main.py` were dropped (for example the list of water
and vegetation output paths), because the results are now shown visually.

### 4.4 Results are displayed in tabs

After a run, or whenever the results folder already contains outputs, the page shows five tabs.
A tab shows "Not produced yet" for any file that is missing.

| Tab | Content |
|-----|---------|
| **RGB** | RGB composite after quality masking, next to a true-colour view of the reflectance cube before masking |
| **Water** | MNDWI map and the water-mask visual (blue: water, grey: non-water, red: excluded) |
| **Vegetation** | Vegetation-mask visual and a grid of the 9 indices: NDVI, GNDVI, NDRE, MSAVI, NDWI_Gao, VII_Zhang2012, LWAI_968, LWAI_1181, WDI_article |
| **Mineral candidates** | True-colour view of the bare-soil cube (water and vegetation masked out) |
| **Bands & QC** | Tables of all bands and clean bands, the QC report, and a line chart of a chosen QC metric against wavelength |

### 4.5 Image display helpers

These functions were added to turn the GeoTIFF outputs into images the browser can show:

- `read_raster`: reads a small raster with `tifffile`, or with `rasterio` if that fails, and
  converts it to `(H, W)` or `(H, W, C)`.
- `stretch_rgb`: applies a 2–98 % stretch per channel and converts to 8-bit.
- `read_cube_rgb`: builds a true-colour image from a hyperspectral cube by picking the bands
  closest to the R/G/B target wavelengths in the bands CSV.
- `render_index_map`: draws a single-band index with matplotlib (2–98 % stretch, colour bar,
  NaN shown in black) and returns a PNG.
- `show_image`: picks the right display for a file (RGB, mask or index map).

The read and render functions are cached with `st.cache_data`. The file's modification time is part
of the cache key, so an image is re-read when the file is rewritten. matplotlib uses the headless
`Agg` backend because the app runs as a server.

## 5. Things to know when using the app

- **Changing a parameter does not recompute anything while "Skip steps whose output already exists"
  is on.** Skipping only checks whether the output file exists. For example, a new MNDWI threshold
  is ignored if the water mask is already on disk. Untick the option, or delete the outputs, before
  re-running with new parameters.
- **Changing the prefix changes which files the tabs look for.** Results created with another
  prefix are shown as "Not produced yet".
- **The "Reflectance before quality masking" image is never cropped**, so its extent can differ
  from the RGB composite next to it when crop is enabled.
- **Only one config is processed per run.** To process a whole folder without a UI, `main.py`
  still works.
- `DEFAULT_CONFIGS_DIR` (and `configs_dir` in `main.py`) is an absolute path on one developer's
  machine; change it, or type another folder into the sidebar.

## 6. Desktop application

[`main_streamlit_desktop.py`](main_streamlit_desktop.py) runs the same Streamlit app in a native
window instead of a browser tab. It uses the
[`streamlit-desktop-app`](https://pypi.org/project/streamlit-desktop-app/) package, which:

1. finds a free port on `localhost`;
2. starts the Streamlit server for `main_streamlit.py` in a background process;
3. opens a native window with [pywebview](https://pywebview.flowrl.com/) that shows the app;
4. stops the server when the window is closed.

On Linux, pywebview needs either GTK or Qt. GTK's Python bindings are not installed, so the app
uses Qt through PySide6, QtWebEngine and `qtpy` (all listed in `pyproject.toml`). The launcher sets
`PYWEBVIEW_GUI=qt` and `QT_API=pyside6` to pick that backend directly.

`main_gui.py` and `desktop_app.py` in the same folder were earlier attempts (a Qt interface,
and a hand-written PySide6 wrapper). `main_streamlit_desktop.py` replaces them.

### 6.1 Running it without building

From the repository root:

```bash
uv run clean_src/00-archives/main_streamlit_desktop.py
```

This opens a 1400 × 900 window titled "MIWARE-HYP – EnMAP preprocessing". Use this mode during
development: code changes are picked up when the app is restarted, with no build needed.

### 6.2 Building the desktop executable

`streamlit-desktop-app build` wraps [PyInstaller](https://pyinstaller.org/). It creates its own
small launcher for `main_streamlit.py`, adds the script and Streamlit to the bundle, and runs
PyInstaller. Run it **from the repository root** (the `--paths clean_src` option is relative to it):

```bash
uv sync

uv run streamlit-desktop-app build clean_src/00-archives/main_streamlit.py \
    --name MIWARE-HYP \
    --pyinstaller-options --noconfirm \
        --paths clean_src \
        --collect-all rasterio \
        --collect-all PySide6 \
        --hidden-import qtpy \
        --hidden-import utils.enmap_band_utils \
        --hidden-import utils.enmap_crop_image \
        --hidden-import utils.analyse_hyperspectral_image \
        --hidden-import utils.enmap_rgb_extraction \
        --hidden-import enmap_quality_mask \
        --hidden-import enmap_water_indices \
        --hidden-import enmap_vegetation_indices \
        --hidden-import preprocessing.mask_enmap \
        --hidden-import preprocessing.enmap_clean_bands \
        --hidden-import preprocessing.rescaling_image \
    --streamlit-options --server.maxUploadSize=4096
```

What each option does:

| Option | Why it is needed |
|--------|------------------|
| `--name MIWARE-HYP` | Name of the executable and output folder. It is also used as the window title. |
| `--noconfirm` | Overwrites an earlier build without asking. |
| `--paths clean_src` | Lets PyInstaller find the project packages (`utils`, `preprocessing`, `enmap_*`). |
| `--collect-all rasterio` | Bundles GDAL/PROJ data files that rasterio needs at runtime. |
| `--collect-all PySide6`, `--hidden-import qtpy` | Bundles Qt and QtWebEngine for the pywebview window. |
| `--hidden-import <project module>` (×10) | **Required.** See below. |
| `--streamlit-options --server.maxUploadSize=4096` | Streamlit settings for the built app (upload limit in MB). |

**Why the project modules must be listed by hand.** `main_streamlit.py` is added to the bundle as
a data file, so PyInstaller does not analyse its imports. Instead, `streamlit-desktop-app` turns
each `from X import f` into `--hidden-import X.f`. For the project code that gives names like
`utils.enmap_band_utils.recover_wavelet_band_info`. PyInstaller cannot import those as modules
and logs `ERROR: Hidden import '…' not found`, so the modules themselves are left out.
Without the ten explicit `--hidden-import` lines, the build "succeeds" but the app fails
with `ModuleNotFoundError` as soon as it opens. If you add an import of a new project module to
`main_streamlit.py`, add a matching `--hidden-import` line.

The build takes about 1–2 minutes. The following messages are expected and can be ignored:
- `ERROR: Hidden import '<module>.<function>' not found`, as long as the module is in the list
  above;
- `missing module named scipy…` warnings.

### 6.3 Build output

The build writes into the current folder (the repository root):

| Path | Content |
|------|---------|
| `dist/MIWARE-HYP/MIWARE-HYP` | The executable (`MIWARE-HYP.exe` on Windows) |
| `dist/MIWARE-HYP/_internal/` | Python, the libraries and Qt. Must stay next to the executable. |
| `build/` | PyInstaller working files. Can be deleted. |
| `MIWARE-HYP.spec` | Generated PyInstaller spec. Can be deleted, because the command regenerates it. |

Add `dist/`, `build/` and `*.spec` to `.gitignore`. The `dist/MIWARE-HYP/` folder is about
**1.3 GB**, mostly because of `--collect-all PySide6`.

To launch or distribute the app:

```bash
./dist/MIWARE-HYP/MIWARE-HYP
```

Copy or zip the **whole** `dist/MIWARE-HYP/` folder. The executable alone does not work.

### 6.4 Limitations

- **The build only runs on the system it was built on.** PyInstaller does not cross-compile. Build
  on Linux for Linux and on Windows for Windows. Building on the oldest Linux distribution you
  need to support is safest, because of glibc compatibility.
- **Windows:** the launcher generated by `build` does not set `PYWEBVIEW_GUI=qt`, so on Windows
  pywebview looks for its native backend, which needs `pythonnet` (not installed). Either add
  `pythonnet` to the dependencies before building, or set the environment variable
  `PYWEBVIEW_GUI=qt` before starting the executable.
- **The built app does not use `main_streamlit_desktop.py`.** `build` generates its own launcher.
  The window is titled after `--name` and opens at pywebview's default size (1024 × 768), not at
  the size set in `main_streamlit_desktop.py`.
- **Paths are not bundled.** The config folder (`DEFAULT_CONFIGS_DIR`) and the data/result paths in
  the JSON configs are still absolute paths on disk. On another machine, type the config folder in
  the sidebar and make sure the paths in the configs exist there.
- **Rebuild after every code change.** The executable contains a frozen copy of
  `main_streamlit.py` and the project modules.
