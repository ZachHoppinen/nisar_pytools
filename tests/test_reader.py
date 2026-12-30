"""Tests for nisar_pytools.io.reader (open_nisar entry point)."""

import os

import dask.array as da
import pytest
import xarray as xr

from nisar_pytools import open_nisar


class TestOpenNisar:
    def test_returns_datatree_gslc(self, gslc_h5):
        dt = open_nisar(gslc_h5)
        assert isinstance(dt, xr.DataTree)

    def test_returns_datatree_gunw(self, gunw_h5):
        dt = open_nisar(gunw_h5)
        assert isinstance(dt, xr.DataTree)

    def test_product_type_attr_gslc(self, gslc_h5):
        dt = open_nisar(gslc_h5)
        assert dt.attrs["product_type"] == "GSLC"

    def test_product_type_attr_gunw(self, gunw_h5):
        dt = open_nisar(gunw_h5)
        assert dt.attrs["product_type"] == "GUNW"

    def test_product_type_attr_gcov(self, gcov_h5):
        dt = open_nisar(gcov_h5)
        assert dt.attrs["product_type"] == "GCOV"

    def test_sband_file_opens(self, gslc_sband_h5):
        """S-band files hold their data under science/SSAR, not science/LSAR."""
        dt = open_nisar(gslc_sband_h5)
        assert dt.attrs["product_type"] == "GSLC"
        assert list(dt["science"].children) == ["SSAR"]
        ds = dt["science/SSAR/GSLC/grids/frequencyA"].dataset
        assert isinstance(ds["RH"].data, da.Array)
        assert ds["RH"].dims == ("y", "x")
        assert ds.rio.crs is not None

    def test_gcov_covariance_terms_on_grid(self, gcov_h5):
        dt = open_nisar(gcov_h5)
        ds = dt["science/LSAR/GCOV/grids/frequencyA"].dataset
        assert ds["HHHH"].dims == ("y", "x")
        assert isinstance(ds["HHHH"].data, da.Array)
        assert ds.rio.crs.to_epsg() == 32611

    def test_lazy_by_default(self, gslc_h5):
        dt = open_nisar(gslc_h5)
        freq_a = dt["science/LSAR/GSLC/grids/frequencyA"].dataset
        assert isinstance(freq_a["HH"].data, da.Array)

    def test_coordinates_present(self, gslc_h5):
        dt = open_nisar(gslc_h5)
        freq_a = dt["science/LSAR/GSLC/grids/frequencyA"].dataset
        assert "x" in freq_a.coords
        assert "y" in freq_a.coords

    def test_file_handle_kept_alive(self, gslc_h5):
        from nisar_pytools.io.reader import _open_files

        dt = open_nisar(gslc_h5)
        # File handle should be in the module-level set
        assert len(_open_files) >= 1
        # The lazy data should be computable (file is open)
        freq_a = dt["science/LSAR/GSLC/grids/frequencyA"].dataset
        _ = freq_a["HH"].values

    def test_invalid_path_raises(self):
        with pytest.raises(FileNotFoundError):
            open_nisar("/nonexistent/path/file.h5")

    def test_not_hdf5_raises(self, tmp_path):
        path = tmp_path / "fake.h5"
        path.write_text("not hdf5")
        with pytest.raises(ValueError, match="Not a valid HDF5 file"):
            open_nisar(path)

    def test_crs_assigned(self, gslc_h5):
        dt = open_nisar(gslc_h5)
        freq_a = dt["science/LSAR/GSLC/grids/frequencyA"].dataset
        assert freq_a["HH"].rio.crs is not None
        assert freq_a["HH"].rio.crs.to_epsg() == 32611

    def test_accepts_string_path(self, gslc_h5):
        dt = open_nisar(str(gslc_h5))
        assert dt.attrs["product_type"] == "GSLC"

    def test_data_computable(self, gslc_h5):
        """Verify lazy arrays can actually be computed."""
        dt = open_nisar(gslc_h5)
        freq_a = dt["science/LSAR/GSLC/grids/frequencyA"].dataset
        result = freq_a["HH"].values
        assert result.shape == (8, 10)

    def test_gunw_multi_resolution_accessible(self, gunw_h5):
        dt = open_nisar(gunw_h5)
        base = "science/LSAR/GUNW/grids/frequencyA"
        unwrapped = dt[f"{base}/unwrappedInterferogram/HH"].dataset
        wrapped = dt[f"{base}/wrappedInterferogram/HH"].dataset
        assert unwrapped["unwrappedPhase"].shape == (6, 8)
        assert wrapped["wrappedInterferogram"].shape == (12, 16)


class TestIntegration:
    @pytest.mark.integration
    def test_real_gslc(self):
        path = os.environ.get("NISAR_TEST_GSLC")
        if not path:
            pytest.skip("Set NISAR_TEST_GSLC env var to a real GSLC .h5 file")
        dt = open_nisar(path)
        assert dt.attrs["product_type"] == "GSLC"
        assert "science" in dt.children

    @pytest.mark.integration
    def test_real_gunw(self):
        path = os.environ.get("NISAR_TEST_GUNW")
        if not path:
            pytest.skip("Set NISAR_TEST_GUNW env var to a real GUNW .h5 file")
        dt = open_nisar(path)
        assert dt.attrs["product_type"] == "GUNW"
        assert "science" in dt.children

    @pytest.mark.integration
    def test_real_gcov(self):
        path = os.environ.get("NISAR_TEST_GCOV")
        if not path:
            pytest.skip("Set NISAR_TEST_GCOV env var to a real GCOV .h5 file")
        dt = open_nisar(path)
        assert dt.attrs["product_type"] == "GCOV"
        assert "science" in dt.children
