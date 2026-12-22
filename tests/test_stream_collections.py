"""The streaming defaults must reach every collection ASF publishes a type in."""

import sys
from types import SimpleNamespace

import pytest

from nisar_pytools.io.search import MATURITIES, _collection_names
from nisar_pytools.io.stream_l0b import L0B_SHORT_NAMES, open_remote_l0b
from nisar_pytools.io.stream_rslc import RSLC_SHORT_NAMES, open_remote_rslc


@pytest.mark.parametrize(
    "product_type, short_names", [("RSLC", RSLC_SHORT_NAMES), ("RRSD", L0B_SHORT_NAMES)]
)
def test_defaults_cover_every_maturity_in_order(product_type, short_names):
    expected = [n for m in MATURITIES for n in _collection_names(product_type, m)]
    assert list(short_names) == expected


@pytest.mark.parametrize(
    "open_remote, collection",
    [(open_remote_rslc, "NISAR_L1_RSLC_V1"), (open_remote_l0b, "NISAR_L0B_RRSD_V1")],
)
def test_validated_granule_is_found_by_default(monkeypatch, open_remote, collection):
    """Validated granules raised "not found": only the older tiers were searched."""

    class Opened(Exception):
        pass

    def fake_open(results, **kwargs):
        raise Opened(results)

    fake = SimpleNamespace(
        __store__=object(),
        search_data=lambda short_name, readable_granule_name: (
            [readable_granule_name] if short_name == collection else []
        ),
        open=fake_open,
    )
    monkeypatch.setitem(sys.modules, "earthaccess", fake)
    with pytest.raises(Opened):
        open_remote("GRANULE.h5")
