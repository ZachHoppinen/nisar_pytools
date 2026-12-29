"""Tests for nisar_pytools.io.bhoonidhi (S-band search and download).

Unit tests mock the requests session and the netrc lookup, so nothing here
touches the network or the real credentials.
"""

from unittest.mock import MagicMock, patch

import h5py
import pytest

from nisar_pytools.io import bhoonidhi
from nisar_pytools.io.bhoonidhi import download_sband, find_nisar_sband

_ID_1 = ("NISAR_S2_PR_GSLC_039_069_A_012_2500_CRNA_A_20261227T232027"
         "_20261227T232032_P00500_M_P_I_001")
_ID_2 = ("NISAR_S2_PR_GSLC_039_069_A_011_2500_CRNA_A_20261227T232018"
         "_20261227T232030_P00500_M_P_I_001")
_AOI = [90.5, 19.3, 93.0, 20.3]


def _response(status_code=200, json_body=None, chunks=None, full_size=None):
    """Build a mock HTTP response.

    ``full_size`` is the size of the whole file on the server; it defaults to
    the size of the chunks, which is right for a complete 200 response. A
    smaller set of chunks models a transfer that ends early.
    """
    chunks = chunks or []
    sent_size = sum(len(chunk) for chunk in chunks)
    full_size = sent_size if full_size is None else full_size
    response = MagicMock()
    response.status_code = status_code
    response.json.return_value = json_body or {}
    response.iter_content.return_value = chunks
    response.headers = {
        # A 200 declares the whole file; a 206 declares only the range sent
        "Content-Length": str(sent_size if status_code == 206 else full_size),
        "Content-Range": f"bytes {full_size - sent_size}-{full_size - 1}/{full_size}",
    }
    return response


def _token_response():
    return _response(json_body={
        "userId": "someone", "access_token": "access", "refresh_token": "refresh",
        "token_type": "Bearer", "expires_in": 1200,
    })


def _item(product_id, online="Y"):
    return {"id": product_id, "properties": {"Online": online}}


def _page(items, next_token=None):
    """Build a STAC search page, with a next link when there is another page."""
    links = []
    if next_token is not None:
        links.append({"rel": "next", "method": "POST", "body": {"token": next_token}})
    return _response(json_body={"features": items, "links": links})


@pytest.fixture
def session():
    """Patch the session and netrc; search posts are queued per test."""
    mock_session = MagicMock()
    mock_session.headers = {}
    mock_session.search_pages = []
    mock_session.search_bodies = []

    def post(url, json=None, **kwargs):
        if url.endswith("/auth/token"):
            return _token_response()
        if url.endswith("/data/search"):
            # Copy the body, since the caller reuses and mutates one dict
            mock_session.search_bodies.append(dict(json))
            return mock_session.search_pages.pop(0)
        return _response()

    mock_session.post.side_effect = post
    mock_netrc = MagicMock()
    mock_netrc.authenticators.return_value = ("someone", None, "secret")
    with patch.object(bhoonidhi.requests, "Session", return_value=mock_session), \
         patch.object(bhoonidhi.netrc, "netrc", return_value=mock_netrc):
        mock_session.netrc = mock_netrc
        yield mock_session


def _valid_sband_bytes(tmp_path):
    """Bytes of a minimal valid S-band NISAR HDF5 file."""
    source = tmp_path / "source.h5"
    with h5py.File(source, "w") as f:
        ident = f.create_group("science/SSAR/identification")
        ident.create_dataset("productType", data=b"GSLC")
        f.create_group("science/SSAR/GSLC/grids/frequencyA")
    return source.read_bytes()


class TestLogin:
    def test_bearer_token_set_and_env_auth_off(self, session):
        session.search_pages = [_page([])]
        find_nisar_sband(_AOI, "2026-11-01", "2026-12-29")
        assert session.headers["Authorization"] == "Bearer access"
        # trust_env on would let requests overwrite the bearer header from netrc
        assert session.trust_env is False

    def test_missing_netrc_entry_raises(self, session):
        session.netrc.authenticators.return_value = None
        with pytest.raises(ValueError, match="netrc"):
            find_nisar_sband(_AOI, "2026-11-01", "2026-12-29")


class TestFindNisarSband:
    def test_urls_and_request_body(self, session):
        session.search_pages = [_page([_item(_ID_1), _item(_ID_2)])]
        urls = find_nisar_sband(_AOI, "2026-11-01", "2026-12-29")
        assert urls == [
            f"https://bhoonidhi-api.nrsc.gov.in/download?id={_ID_1}&collection=NISAR_SSAR_GSLC",
            f"https://bhoonidhi-api.nrsc.gov.in/download?id={_ID_2}&collection=NISAR_SSAR_GSLC",
        ]
        body = session.search_bodies[0]
        assert body["collections"] == ["NISAR_SSAR_GSLC"]
        assert body["datetime"] == "2026-11-01T00:00:00Z/2026-12-29T00:00:00Z"
        assert body["intersects"]["type"] == "Polygon"
        assert body["limit"] == 500

    def test_product_type_sets_collection(self, session):
        session.search_pages = [_page([_item(_ID_1)])]
        urls = find_nisar_sband(_AOI, "2026-11-01", "2026-12-29", product_type="gunw")
        assert urls[0].endswith("collection=NISAR_SSAR_GUNW")

    def test_unknown_product_type_raises(self, session):
        with pytest.raises(ValueError, match="product_type"):
            find_nisar_sband(_AOI, "2026-11-01", "2026-12-29", product_type="SME2")

    def test_no_results_404_returns_empty(self, session):
        session.search_pages = [_response(status_code=404)]
        assert find_nisar_sband(_AOI, "2026-11-01", "2026-12-29") == []

    def test_pagination_resends_body_with_token(self, session):
        session.search_pages = [_page([_item(_ID_1)], next_token="next:abc"), _page([_item(_ID_2)])]
        urls = find_nisar_sband(_AOI, "2026-11-01", "2026-12-29")
        assert len(urls) == 2
        assert "token" not in session.search_bodies[0]
        assert session.search_bodies[1]["token"] == "next:abc"
        assert session.search_bodies[1]["collections"] == ["NISAR_SSAR_GSLC"]

    def test_max_results_stops_paging(self, session):
        session.search_pages = [_page([_item(_ID_1), _item(_ID_2)], next_token="next:abc")]
        urls = find_nisar_sband(_AOI, "2026-11-01", "2026-12-29", max_results=1)
        assert len(urls) == 1
        assert session.search_bodies[0]["limit"] == 1
        assert len(session.search_bodies) == 1

    def test_offline_products_dropped_with_warning(self, session, caplog):
        session.search_pages = [_page([_item(_ID_1), _item(_ID_2, online="N")])]
        urls = find_nisar_sband(_AOI, "2026-11-01", "2026-12-29")
        assert len(urls) == 1 and _ID_1 in urls[0]
        assert "1 of 2 products are not on online storage" in caplog.text

    def test_logs_out_with_refresh_token(self, session):
        session.search_pages = [_page([])]
        find_nisar_sband(_AOI, "2026-11-01", "2026-12-29")
        logout_call = session.post.call_args_list[-1]
        assert logout_call.args[0].endswith("/auth/logout")
        assert logout_call.kwargs["headers"] == {"Authorization": "Bearer refresh"}


class TestDownloadSband:
    _URL = f"https://bhoonidhi-api.nrsc.gov.in/download?id={_ID_1}&collection=NISAR_SSAR_GSLC"

    def test_writes_file_named_for_product_id(self, session, tmp_path):
        content = _valid_sband_bytes(tmp_path)
        session.get.return_value = _response(chunks=[content])
        out_dir = tmp_path / "out"
        paths = download_sband([self._URL], out_dir)
        assert paths == [out_dir / f"{_ID_1}.h5"]
        assert paths[0].read_bytes() == content
        assert list(out_dir.glob("*.part")) == []

    def test_existing_file_skipped(self, session, tmp_path):
        existing = tmp_path / f"{_ID_1}.h5"
        existing.write_bytes(b"already here")
        paths = download_sband([self._URL], tmp_path)
        assert paths == [existing]
        session.get.assert_not_called()

    def test_reprocess_downloads_again(self, session, tmp_path):
        existing = tmp_path / f"{_ID_1}.h5"
        existing.write_bytes(b"old")
        session.get.return_value = _response(chunks=[b"new"])
        download_sband([self._URL], tmp_path, reprocess=True, validate=False)
        assert existing.read_bytes() == b"new"

    def test_invalid_file_discarded_after_retries(self, session, tmp_path, monkeypatch):
        monkeypatch.setattr(bhoonidhi.time, "sleep", lambda seconds: None)
        session.get.return_value = _response(chunks=[b"not hdf5"])
        paths = download_sband([self._URL], tmp_path, retries=2)
        assert paths == []
        assert session.get.call_count == 2
        assert list(tmp_path.iterdir()) == []

    def test_retry_waits_then_succeeds(self, session, tmp_path, monkeypatch):
        waits = []
        monkeypatch.setattr(bhoonidhi.time, "sleep", waits.append)
        rate_limited = _response(status_code=429)
        rate_limited.raise_for_status.side_effect = bhoonidhi.requests.HTTPError("429")
        session.get.side_effect = [rate_limited, _response(chunks=[b"data"])]
        paths = download_sband([self._URL], tmp_path, validate=False)
        assert len(paths) == 1
        assert waits == [60]

    def test_stalled_transfer_resumes_with_range(self, session, tmp_path, monkeypatch):
        monkeypatch.setattr(bhoonidhi.time, "sleep", lambda seconds: None)

        def stalling_chunks(chunk_size):
            yield b"first "
            raise bhoonidhi.requests.ConnectionError("Read timed out.")

        stalled = _response(full_size=11)
        stalled.iter_content.side_effect = stalling_chunks
        resumed = _response(status_code=206, chunks=[b"second"], full_size=12)
        session.get.side_effect = [stalled, resumed]

        paths = download_sband([self._URL], tmp_path, validate=False)
        assert paths[0].read_bytes() == b"first second"
        # First request asks for the whole file, the second only for the rest
        assert session.get.call_args_list[0].kwargs["headers"] == {}
        assert session.get.call_args_list[1].kwargs["headers"] == {"Range": "bytes=6-"}

    def test_partial_file_from_earlier_run_is_resumed(self, session, tmp_path):
        (tmp_path / f"{_ID_1}.h5.part").write_bytes(b"first ")
        session.get.return_value = _response(status_code=206, chunks=[b"second"], full_size=12)
        paths = download_sband([self._URL], tmp_path, validate=False)
        assert paths[0].read_bytes() == b"first second"
        assert session.get.call_args.kwargs["headers"] == {"Range": "bytes=6-"}

    def test_range_ignored_restarts_from_zero(self, session, tmp_path):
        (tmp_path / f"{_ID_1}.h5.part").write_bytes(b"stale bytes")
        session.get.return_value = _response(status_code=200, chunks=[b"whole file"])
        paths = download_sband([self._URL], tmp_path, validate=False)
        assert paths[0].read_bytes() == b"whole file"

    def test_complete_partial_file_is_finished_on_416(self, session, tmp_path):
        (tmp_path / f"{_ID_1}.h5.part").write_bytes(b"all of it")
        session.get.return_value = _response(status_code=416)
        paths = download_sband([self._URL], tmp_path, validate=False)
        assert paths[0].read_bytes() == b"all of it"

    def test_short_transfer_keeps_partial_file(self, session, tmp_path, monkeypatch):
        monkeypatch.setattr(bhoonidhi.time, "sleep", lambda seconds: None)
        # Server closes cleanly after 4 of 10 bytes, every time
        session.get.side_effect = [
            _response(chunks=[b"data"], full_size=10),
            _response(status_code=206, chunks=[], full_size=10),
            _response(status_code=206, chunks=[], full_size=10),
        ]
        paths = download_sband([self._URL], tmp_path, retries=2)
        assert paths == []
        assert (tmp_path / f"{_ID_1}.h5.part").read_bytes() == b"data"

    def test_progress_resets_the_retry_count(self, session, tmp_path, monkeypatch):
        monkeypatch.setattr(bhoonidhi.time, "sleep", lambda seconds: None)
        # Four short transfers that each add a byte, then the rest: more
        # interruptions than retries=2 allows, but every one made progress
        responses = [_response(status_code=200, chunks=[b"a"], full_size=6)]
        responses += [_response(status_code=206, chunks=[b"a"], full_size=6) for _ in range(3)]
        responses += [_response(status_code=206, chunks=[b"aa"], full_size=6)]
        session.get.side_effect = responses
        paths = download_sband([self._URL], tmp_path, retries=2, validate=False)
        assert paths[0].read_bytes() == b"aaaaaa"

    def test_reprocess_discards_partial_file(self, session, tmp_path):
        (tmp_path / f"{_ID_1}.h5.part").write_bytes(b"stale")
        session.get.return_value = _response(chunks=[b"new"])
        paths = download_sband([self._URL], tmp_path, reprocess=True, validate=False)
        assert paths[0].read_bytes() == b"new"
        assert session.get.call_args.kwargs["headers"] == {}

    def test_stale_token_refreshed_before_download(self, session, tmp_path, monkeypatch):
        # Clock jumps past the token age limit between login and the download
        clock = iter([0.0, 1000.0, 1000.0])
        monkeypatch.setattr(bhoonidhi.time, "monotonic", lambda: next(clock))
        session.get.return_value = _response(chunks=[b"data"])
        download_sband([self._URL], tmp_path, validate=False)
        token_bodies = [call.kwargs["json"] for call in session.post.call_args_list
                        if call.args[0].endswith("/auth/token")]
        assert [body["grant_type"] for body in token_bodies] == ["password", "refresh_token"]
