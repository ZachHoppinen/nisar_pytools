"""Tests for nisar_pytools.utils.validation."""

import h5py
import pytest

from nisar_pytools.utils.validation import (
    detect_product_type,
    validate_nisar_hdf5,
)


def _make_nisar_h5(path, product_type="GSLC", band="LSAR"):
    """Create a minimal valid NISAR HDF5 file."""
    with h5py.File(path, "w") as f:
        f.attrs["Conventions"] = "CF-1.7"
        ident = f.create_group(f"science/{band}/identification")
        ident.create_dataset("productType", data=product_type.encode())
    return path


class TestValidateNisarHdf5:
    def test_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="File not found"):
            validate_nisar_hdf5(tmp_path / "nonexistent.h5")

    def test_directory_not_file(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="File not found"):
            validate_nisar_hdf5(tmp_path)

    def test_not_hdf5(self, tmp_path):
        path = tmp_path / "fake.h5"
        path.write_text("not an hdf5 file")
        with pytest.raises(ValueError, match="Not a valid HDF5 file"):
            validate_nisar_hdf5(path)

    def test_hdf5_missing_science_lsar(self, tmp_path):
        path = tmp_path / "empty.h5"
        with h5py.File(path, "w") as f:
            f.create_group("some/other/group")
        with pytest.raises(ValueError, match="Missing required group"):
            validate_nisar_hdf5(path)

    def test_hdf5_missing_product_type(self, tmp_path):
        path = tmp_path / "no_type.h5"
        with h5py.File(path, "w") as f:
            f.create_group("science/LSAR/identification")
        with pytest.raises(ValueError, match="Missing.*productType"):
            validate_nisar_hdf5(path)

    def test_valid_gslc(self, tmp_path):
        path = _make_nisar_h5(tmp_path / "gslc.h5", "GSLC")
        h5file = validate_nisar_hdf5(path)
        try:
            assert isinstance(h5file, h5py.File)
            assert h5file.id.valid
        finally:
            h5file.close()

    def test_valid_gunw(self, tmp_path):
        path = _make_nisar_h5(tmp_path / "gunw.h5", "GUNW")
        h5file = validate_nisar_hdf5(path)
        try:
            assert isinstance(h5file, h5py.File)
            assert h5file.id.valid
        finally:
            h5file.close()

    def test_accepts_string_path(self, tmp_path):
        path = _make_nisar_h5(tmp_path / "str.h5", "GSLC")
        h5file = validate_nisar_hdf5(str(path))
        try:
            assert h5file.id.valid
        finally:
            h5file.close()

    def test_sband_rejected_by_default(self, tmp_path):
        """L-band-only callers keep their clear error on an S-band file."""
        path = _make_nisar_h5(tmp_path / "sband.h5", "GSLC", band="SSAR")
        with pytest.raises(ValueError, match="Missing required group 'science/LSAR'"):
            validate_nisar_hdf5(path)

    def test_sband_accepted_when_asked(self, tmp_path):
        path = _make_nisar_h5(tmp_path / "sband.h5", "GSLC", band="SSAR")
        h5file = validate_nisar_hdf5(path, bands=("LSAR", "SSAR"))
        try:
            assert h5file.id.valid
        finally:
            h5file.close()

    def test_sband_missing_product_type(self, tmp_path):
        path = tmp_path / "no_type.h5"
        with h5py.File(path, "w") as f:
            f.create_group("science/SSAR/identification")
        with pytest.raises(ValueError, match="Missing 'science/SSAR/identification/productType'"):
            validate_nisar_hdf5(path, bands=("LSAR", "SSAR"))

    def test_neither_band_names_both_groups(self, tmp_path):
        path = tmp_path / "empty.h5"
        with h5py.File(path, "w") as f:
            f.create_group("some/other/group")
        with pytest.raises(ValueError, match="'science/LSAR' or 'science/SSAR'"):
            validate_nisar_hdf5(path, bands=("LSAR", "SSAR"))


class TestDetectProductType:
    def test_gslc(self, tmp_path):
        path = _make_nisar_h5(tmp_path / "gslc.h5", "GSLC")
        with h5py.File(path, "r") as f:
            assert detect_product_type(f) == "GSLC"

    def test_gunw(self, tmp_path):
        path = _make_nisar_h5(tmp_path / "gunw.h5", "GUNW")
        with h5py.File(path, "r") as f:
            assert detect_product_type(f) == "GUNW"

    def test_gcov(self, tmp_path):
        path = _make_nisar_h5(tmp_path / "gcov.h5", "GCOV")
        with h5py.File(path, "r") as f:
            assert detect_product_type(f) == "GCOV"

    def test_sband(self, tmp_path):
        path = _make_nisar_h5(tmp_path / "sband.h5", "GUNW", band="SSAR")
        with h5py.File(path, "r") as f:
            assert detect_product_type(f) == "GUNW"

    def test_unsupported_type(self, tmp_path):
        path = _make_nisar_h5(tmp_path / "rslc.h5", "RSLC")
        with h5py.File(path, "r") as f:
            with pytest.raises(ValueError, match="Unsupported product type"):
                detect_product_type(f)

    def test_missing_dataset(self, tmp_path):
        path = tmp_path / "no_type.h5"
        with h5py.File(path, "w") as f:
            f.create_group("science/LSAR/identification")
        with h5py.File(path, "r") as f:
            with pytest.raises(ValueError, match="Missing"):
                detect_product_type(f)
