"""Tests for what the weekly run skips, and what must still fail."""

from types import SimpleNamespace

import aiohttp
import pytest
import requests
from earthaccess.exceptions import LoginAttemptFailure
from fsspec.exceptions import FSTimeoutError
from yarl import URL

from tests.conftest import _skip_when_down
from tests.outage import outage_reason

_URL = "https://nisar.asf.earthdatacloud.nasa.gov/login?code=secret"


def _http_error(status):
    response = requests.Response()
    response.status_code = status
    response.url = _URL
    return requests.exceptions.HTTPError(f"{status} for url: {_URL}", response=response)


def _aiohttp_error(status):
    info = SimpleNamespace(real_url=URL(_URL))
    return aiohttp.ClientResponseError(info, (), status=status)


def _login_failure(body):
    return LoginAttemptFailure(f"Authentication with Earthdata Login failed with:\n{body}")


def _run_phase(err, marked=True):
    """Drive the hook as pytest does when the phase it wraps raises ``err``."""
    item = SimpleNamespace(get_closest_marker=lambda name: marked or None)
    phase = _skip_when_down(item)
    next(phase)
    phase.throw(err)


class TestOutageSkips:
    @pytest.mark.parametrize(
        "err",
        [
            _http_error(502),
            _aiohttp_error(503),
            requests.exceptions.ConnectionError(),
            requests.exceptions.ReadTimeout(),
            aiohttp.ServerDisconnectedError(),
            FSTimeoutError(),
            _login_failure("<html><h1>502 Bad Gateway</h1></html>"),
        ],
        ids=repr,
    )
    def test_service_down(self, err):
        with pytest.raises(pytest.skip.Exception, match="is down"):
            _run_phase(err)

    def test_seen_through_a_wrapper(self):
        try:
            try:
                raise _http_error(502)
            except requests.exceptions.HTTPError as inner:
                raise RuntimeError("CMR query failed") from inner
        except RuntimeError as err:
            assert outage_reason(err)

    def test_reason_omits_the_login_code(self):
        for err in (_http_error(502), _aiohttp_error(502)):
            assert outage_reason(err) == "nisar.asf.earthdatacloud.nasa.gov answered 502"


class TestRealFailures:
    @pytest.mark.parametrize(
        "err",
        [
            _http_error(401),
            _aiohttp_error(403),
            FileNotFoundError("404"),
            requests.exceptions.SSLError(),
            _login_failure('{"error":"invalid_credentials"}'),
            ValueError("no granule"),
            AssertionError("wrong"),
        ],
        ids=repr,
    )
    def test_still_fail(self, err):
        with pytest.raises(type(err)):
            _run_phase(err)

    def test_unmarked_test_is_never_excused(self):
        with pytest.raises(requests.exceptions.HTTPError):
            _run_phase(_http_error(502), marked=False)
