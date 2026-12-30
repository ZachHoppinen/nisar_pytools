# nisar_pytools

Python tools for finding, downloading and reading
[NISAR](https://nisar.jpl.nasa.gov/) (NASA-ISRO Synthetic Aperture Radar) data.

A NISAR product is a large HDF5 file with a deep group layout. This package
opens one as a lazy `xarray` object, so you can get to a layer and plot it
without learning that layout first.

```python
from nisar_pytools import open_nisar
from nisar_pytools.utils.metadata import get_gunw

dt = open_nisar("NISAR_L2_PR_GUNW_...h5")

ds = get_gunw(dt)
ds.unwrappedPhase.plot()
ds.coherenceMagnitude.plot()
```

```
<xarray.Dataset>
Dimensions:  (y: 4347, x: 4410)
Data variables:
    unwrappedPhase                    (y, x) float32
    coherenceMagnitude                (y, x) float32
    connectedComponents               (y, x) float32
    ionospherePhaseScreen             (y, x) float32
    ionospherePhaseScreenUncertainty  (y, x) float32
```

Nothing is read from disk until you plot or call `.compute()`, so a 2 GB
product opens as fast as a small one.

## What it reads

| Product | `open_nisar` | Helper |
| --- | --- | --- |
| GSLC, geocoded single look complex | yes | `get_slc` |
| GUNW, geocoded unwrapped interferogram | yes | `get_gunw` |
| GCOV, geocoded covariance | yes | none yet, use the tree |

Search covers more types (RSLC, RIFG, RUNW, ROFF, GOFF), and RSLCs can be
streamed and cropped. Both L-band and S-band files open. Most helpers beyond
`open_nisar` are L-band only for now (see [S-band](#s-band)).

## Installation

You need Python 3.10 or newer, and a free
[NASA Earthdata login](https://urs.earthdata.nasa.gov/) to download from ASF.

```sh
pip install nisar-pytools
```

Optional extras:

```sh
pip install nisar-pytools[dolphin]   # prep for dolphin InSAR time series
pip install nisar-pytools[viz]       # plotting helpers (matplotlib)
pip install nisar-pytools[all]       # everything available from PyPI
```

To work on the code, install from source.
[Miniforge](https://github.com/conda-forge/miniforge) is the easiest way to
get `mamba`:

```sh
git clone https://github.com/ZachHoppinen/nisar_pytools.git
cd nisar_pytools
mamba env create -f environment.yml
conda activate nisar_pytools
```

That environment also installs ISCE3, which is only needed to build products
(see [Processing](#processing)). Reading them does not need it.

## Search and download

```python
from nisar_pytools import find_nisar, download_urls

urls = find_nisar(
    aoi=[-115, 43, -114, 44],
    start_date="2025-06-01",
    end_date="2025-12-01",
    product_type="GSLC",
    path_number=77,
    direction="ASCENDING",
)

# Downloads in parallel and checks that each file is a readable HDF5.
fps = download_urls(urls, "local/gslcs/")
```

`find_nisar` arguments:

| Argument | Value |
| --- | --- |
| `aoi` | `[xmin, ymin, xmax, ymax]`, a shapely geometry, or `{"west": -115, "south": 43, "east": -114, "north": 44}` |
| `product_type` | `"GSLC"`, `"GUNW"`, `"RSLC"`, `"GCOV"`, `"RIFG"`, `"RUNW"`, `"ROFF"`, `"GOFF"` |
| `path_number` | track (relative orbit) number, optional |
| `frame` | frame number, optional |
| `direction` | `"ASCENDING"` or `"DESCENDING"`, optional |
| `maturity` | `"validated"`, `"provisional"` or `"beta"`, optional |
| `include_qa` | `True` to also return QA files, default `False` |

For a time series, set `path_number` and `direction` so every file comes from
the same track.

NISAR products are released at several maturity levels. Each level covers its
own date range. They are not reprocessed copies of the same acquisitions. If
you leave `maturity` unset, the search covers all of them and warns when the
results span more than one.

### S-band

S-band (SSAR) products are not at ASF. ISRO distributes them through
[Bhoonidhi](https://bhoonidhi.nrsc.gov.in/bhoonidhi-api/), which has its own
accounts. Your Earthdata login will not work there.

One-time setup:

1. Register at <https://bhoonidhi.nrsc.gov.in/bhoonidhi/login.html>. The user
   ID and password you choose are the ones the API uses.
2. Add this line to `~/.netrc`, creating the file if you do not have one. The
   host must be written exactly as shown:

   ```
   machine bhoonidhi-api.nrsc.gov.in login <userId> password <password>
   ```

3. Make the file private. Python will not read a `~/.netrc` that holds a
   password and is readable by other users:

   ```bash
   chmod 600 ~/.netrc
   ```

After that, searching and downloading work much like the L-band functions:

```python
from nisar_pytools.io import find_nisar_sband, download_sband

urls = find_nisar_sband(
    aoi=[90.5, 19.3, 93.0, 20.3],
    start_date="2026-11-01",
    end_date="2026-12-29",
    product_type="GUNW",
)

fps = download_sband(urls, "local/sband/")
```

Expect S-band downloads to be slow. Files come one at a time to stay inside
Bhoonidhi's rate limits, at about 1 MB/s, and transfers sometimes stall. A
stalled file is not lost. It is kept as `<name>.h5.part` and picks up where it
left off on the next attempt, or the next time you run the same call.

`open_nisar` reads S-band files. Their data sits under `science/SSAR` where
L-band files have `science/LSAR`:

```python
dt = open_nisar(fps[0])
ds = dt["science/SSAR/GUNW/grids/frequencyA/unwrappedInterferogram/RH"].dataset
```

The command line tools, `stack_gslcs`, and the metadata, baseline and quality
helpers only read `science/LSAR` paths so far. For S-band, use the tree
directly as above.

## Reading products

### How a NISAR file is laid out

`open_nisar` returns an `xarray.DataTree` that mirrors the HDF5 groups. A path
in the tree is the same path you would use in `h5dump` or find in the NISAR
product spec.

NISAR keeps nothing at the root, so printing the tree shows
`Data variables: (0)` and one group. That is expected. The data is a few
levels down:

```
/science/LSAR/identification            <- track, frame, times, polygon (attrs)
/science/LSAR/GUNW/grids/frequencyA/
        unwrappedInterferogram/HH       <- unwrapped phase, coherence, ...
        wrappedInterferogram/HH         <- wrapped interferogram, coherence
        pixelOffsets/HH                 <- along-track / slant-range offsets
```

To list every group that holds arrays:

```python
[node.path for node in dt.subtree if node.dataset.data_vars]
```

The helpers below save you from walking the tree by hand, but you can always
index it yourself:

```python
freq_a = dt["science/LSAR/GSLC/grids/frequencyA"].dataset
```

### GUNW layers

A GUNW has three layers. `get_gunw` returns one of them as a Dataset:

```python
from nisar_pytools.utils.metadata import get_gunw

dt = open_nisar("NISAR_L2_PR_GUNW_...h5")

# Defaults: the unwrappedInterferogram layer, HH, invalid pixels masked.
ds = get_gunw(dt)
ds.unwrappedPhase
ds.coherenceMagnitude
ds.connectedComponents

# Name a variable to get a DataArray instead.
unw = get_gunw(dt, variable="unwrappedPhase")

# Turn masking off to get the samples as stored.
ds_raw = get_gunw(dt, valid_mask=False)

# The other two layers.
wrapped = get_gunw(dt, layer="wrappedInterferogram")
offsets = get_gunw(dt, layer="pixelOffsets")
```

You get one layer at a time because the layers are not on the same grid. In a
typical product the unwrapped interferogram and pixel offsets are posted at
80 m and the wrapped interferogram at 20 m, so combining them would mean
resampling.

### GSLC channels

```python
from nisar_pytools.utils.metadata import get_slc

dt = open_nisar("NISAR_L2_PR_GSLC_...h5")

hh = get_slc(dt, polarization="HH")                        # lazy, CRS set, masked
hv = get_slc(dt, polarization="HV")
hh_b = get_slc(dt, polarization="HH", frequency="frequencyB")
hh_raw = get_slc(dt, polarization="HH", valid_mask=False)   # samples as stored
```

### Metadata

```python
from nisar_pytools.utils.metadata import (
    get_orbit_info, get_bounding_polygon,
)

print(get_orbit_info(dt))         # {'track_number': 77, 'frame_number': 24, ...}
print(get_bounding_polygon(dt))   # shapely Polygon in WGS84
print(hh.rio.crs)                 # EPSG:32611
```

`get_acquisition_time` always returns a reference and a secondary time, so the
same code works for a single acquisition and for a pair:

```python
from nisar_pytools.utils.metadata import get_acquisition_time

t = get_acquisition_time(gslc)
t.reference                       # 2025-11-03 12:46:15
t.secondary                       # None, a GSLC is one acquisition

t = get_acquisition_time(gunw)
t.reference                       # 2026-02-15 12:11:20
t.secondary                       # 2026-02-27 12:11:20
(t.secondary - t.reference).days  # 12, the temporal baseline
```

### What masking does

`get_slc` and `get_gunw` set invalid pixels to `NaN` unless you pass
`valid_mask=False`. Integer variables such as `connectedComponents` are
converted to float so they can hold `NaN`.

Which pixels count as invalid comes from the `mask` dataset in the file.

**GSLC.** The mask holds the subswath number of each sample.

| Value | Meaning | Kept |
| --- | --- | --- |
| `0` | a pixel in the interpolation window was invalid or only partly focused | no |
| `1..N` | subswath number | yes |
| `255` | outside the acquisition | no |

**GUNW.** The mask is a three-digit number `WRS`.

| Digit | Meaning | Effect |
| --- | --- | --- |
| `W` | water flag in the reference (1 water, 0 land) | none, water is kept |
| `R` | subswath number in the reference RSLC | dropped if `0` |
| `S` | subswath number in the secondary RSLC | dropped if `0` |

A value of `255` is fill outside the acquisition and is dropped. In code, a
pixel is kept where
`(mask // 10) % 10 != 0 and mask % 10 != 0 and mask != 255`.

Water is not masked, so mask it yourself if you need it gone. Each GUNW layer
has its own mask on its own grid, shared by all polarizations in that layer.

## Stack GSLCs into a time series

```python
from nisar_pytools import stack_gslcs

stack = stack_gslcs(
    ["gslc_date1.h5", "gslc_date2.h5", "gslc_date3.h5"],
    frequency="frequencyA",
    polarization="HH",
)
```

The result is sorted by time and lazy, with the CRS set. The files are checked
to be on the same grid first.

## Command line

Installing the package adds a `nisar_pytools` command.

### Export to GeoTIFF

Writes the common bands of a product as GeoTIFFs you can drop into QGIS. Run
`nisar_pytools to-geotiff --help` for the full list of bands.

```bash
# Every default band, written next to the .h5
# GUNW -> unwrapped_phase, wrapped_phase, coherence, ionosphere
# GSLC -> amplitude (10*log10(|SLC|^2) in dB)
nisar_pytools to-geotiff NISAR_L2_PR_GUNW_...h5

# One band and polarization, into a chosen directory
nisar_pytools to-geotiff NISAR_L2_PR_GUNW_...h5 \
    --band unwrapped_phase --pol HH --output-dir /tmp/gunw_tifs

# Crop a large GSLC to a lat/lon box
nisar_pytools to-geotiff NISAR_L2_PR_GSLC_...h5 \
    --bbox-wgs84 -118.5 41.0 -118.3 41.2

# The same crop in the file's own CRS (UTM meters here)
nisar_pytools to-geotiff NISAR_L2_PR_GSLC_...h5 \
    --bbox 380000 4540000 400000 4565000

# GSLC amplitude on frequency B
nisar_pytools to-geotiff NISAR_L2_PR_GSLC_...h5 --freq B
```

Outputs are tiled GeoTIFFs named `<h5_stem>_<band>_<frequency>_<pol>.tif`.
Data is written a chunk at a time, so a full-resolution 41 GB GSLC needs about
330 MB of memory.

### Summarize a file

```bash
nisar_pytools info NISAR_L2_PR_GUNW_...h5
nisar_pytools info NISAR_L2_PR_GSLC_...h5 --json
```

Prints the product type and version, file size, acquisition times, track,
frame, direction, polarizations, the shape and resolution of each grid, and
the extent in the file's CRS and in WGS84.

For a GUNW it also prints coherence and unwrapped-phase statistics, a summary
of the connected components, and the perpendicular and parallel baselines.

## Processing

Everything above is about reading products. The
[processing reference](docs/processing.md) covers making them: interferograms,
coherence, multilooking, unwrapping, the RSLC to GUNW pipeline, dolphin prep,
phase linking, polarimetric decomposition and local incidence angle.

## Contributing

Contributions are welcome. Open an issue to suggest a change, or fork the repo
and send a pull request.

## License

MIT. See `LICENSE.txt`.
