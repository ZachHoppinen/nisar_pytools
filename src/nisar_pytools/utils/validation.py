"""Validation utilities for NISAR HDF5 files."""

from __future__ import annotations

from pathlib import Path

import h5py

#: radar band groups a NISAR file can hold under ``science/``: L-band and S-band
SCIENCE_BANDS = ("LSAR", "SSAR")
SUPPORTED_PRODUCTS = {"GCOV", "GSLC", "GUNW"}
VALID_FREQUENCIES = {"frequencyA", "frequencyB"}
VALID_POLARIZATIONS = {"HH", "HV", "VH", "VV"}


def validate_nisar_hdf5(
    filepath: str | Path, bands: tuple[str, ...] = ("LSAR",)
) -> h5py.File:
    """Validate that a file is a readable NISAR HDF5 file and return an open handle.

    Checks:
    1. Path exists and is a file
    2. File is valid HDF5
    3. Contains a ``science/<band>/`` group for one of ``bands``
    4. Contains ``science/<band>/identification/productType``

    Parameters
    ----------
    filepath : str or Path
        Path to the HDF5 file.
    bands : tuple of str
        Radar band groups to accept, from ``SCIENCE_BANDS``. Default is L-band
        only, since most tools here read ``science/LSAR`` paths.

    Returns
    -------
    h5py.File
        Open file handle (caller is responsible for lifetime management).

    Raises
    ------
    FileNotFoundError
        Path does not exist or is not a file.
    ValueError
        Not a valid HDF5 file or missing required NISAR structure.
    """
    filepath = Path(filepath)
    if not filepath.is_file():
        raise FileNotFoundError(f"File not found: {filepath}")

    if not h5py.is_hdf5(filepath):
        raise ValueError(f"Not a valid HDF5 file: {filepath}")

    h5file = h5py.File(filepath, "r")
    try:
        # Find which of the accepted band groups this file holds
        groups = [f"science/{band}" for band in bands]
        present = [group for group in groups if group in h5file]
        if not present:
            raise ValueError(
                f"Missing required group {' or '.join(repr(g) for g in groups)} "
                f"— not a NISAR file: {filepath}"
            )
        product_type_path = f"{present[0]}/identification/productType"
        if product_type_path not in h5file:
            raise ValueError(
                f"Missing '{product_type_path}' dataset — cannot determine product type: "
                f"{filepath}"
            )
    except Exception:
        h5file.close()
        raise

    return h5file


def detect_product_type(h5file: h5py.File) -> str:
    """Read the product type from a validated NISAR HDF5 file.

    Parameters
    ----------
    h5file : h5py.File
        Open, validated NISAR HDF5 file.

    Returns
    -------
    str
        Product type string, e.g. ``"GSLC"`` or ``"GUNW"``.

    Raises
    ------
    ValueError
        Product type dataset missing or value not recognized.
    """
    # The product type sits under whichever band group the file holds
    candidate_paths = [f"science/{band}/identification/productType" for band in SCIENCE_BANDS]
    present = [path for path in candidate_paths if path in h5file]
    if not present:
        raise ValueError(f"Missing '{candidate_paths[0]}' dataset")

    raw = h5file[present[0]][()]
    product_type = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
    product_type = product_type.strip()

    if product_type not in SUPPORTED_PRODUCTS:
        raise ValueError(
            f"Unsupported product type '{product_type}'. "
            f"Supported: {sorted(SUPPORTED_PRODUCTS)}"
        )

    return product_type


def validate_frequency(frequency: str) -> str:
    """Validate a NISAR frequency group name.

    Parameters
    ----------
    frequency : str
        Frequency group (e.g. ``"frequencyA"``).

    Returns
    -------
    str
        The validated frequency string.

    Raises
    ------
    ValueError
        If not a recognized NISAR frequency.
    """
    if frequency not in VALID_FREQUENCIES:
        raise ValueError(
            f"frequency must be one of {sorted(VALID_FREQUENCIES)}, "
            f"got '{frequency}'"
        )
    return frequency


def validate_polarization(polarization: str) -> str:
    """Validate a SAR polarization channel name.

    Parameters
    ----------
    polarization : str
        Polarization (e.g. ``"HH"``, ``"HV"``).

    Returns
    -------
    str
        The validated polarization string.

    Raises
    ------
    ValueError
        If not a recognized SAR polarization.
    """
    if polarization not in VALID_POLARIZATIONS:
        raise ValueError(
            f"polarization must be one of {sorted(VALID_POLARIZATIONS)}, "
            f"got '{polarization}'"
        )
    return polarization
