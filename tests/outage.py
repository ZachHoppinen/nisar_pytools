"""Tell an ASF or Earthdata outage from a failure worth reporting.

The weekly job exists to notice upstream changes, so only a service failing to
answer counts as an outage: a 5xx, a timeout, or no connection. Rejected
credentials and missing products (401, 403, 404) still fail.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Iterator
from urllib.parse import urlparse

import requests

_GATEWAY = re.compile(
    r"\b50[0234]\b|bad gateway|service (temporarily )?unavailable|gateway time-?out",
    re.IGNORECASE,
)


def _chain(err: BaseException | None) -> Iterator[BaseException]:
    """An exception and everything it was raised from or while handling."""
    seen = set()
    while err is not None and id(err) not in seen:
        seen.add(id(err))
        yield err
        err = err.__cause__ or err.__context__


def _status(err: BaseException) -> tuple[int | None, str]:
    """HTTP status and host from a requests or aiohttp error."""
    response = getattr(err, "response", None)
    if response is not None:
        return response.status_code, urlparse(response.url or "").hostname or "server"
    info = getattr(err, "request_info", None)
    if info is not None:
        return getattr(err, "status", None), info.real_url.host or "server"
    return None, "server"


def outage_reason(err: BaseException) -> str | None:
    """Why this error means a service is down, or None when it does not.

    The chain is walked because asf_search and earthaccess wrap what the HTTP
    library raised. Only the host is reported: URLs can carry a login code.
    """
    import aiohttp
    from earthaccess.exceptions import LoginAttemptFailure

    for link in _chain(err):
        status, host = _status(link)
        if status is not None:
            if status >= 500:
                return f"{host} answered {status}"
            continue
        # A certificate problem can be ours, though both libraries class it as
        # a connection error.
        if isinstance(link, (requests.exceptions.SSLError, aiohttp.ClientSSLError)):
            return None
        if isinstance(link, LoginAttemptFailure) and _GATEWAY.search(str(link)):
            # earthaccess keeps the response body but not its status. Earthdata
            # answers a bad password in JSON, a gateway with an error page.
            return "Earthdata Login answered with a gateway error"
        if isinstance(
            link,
            (
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
                requests.exceptions.ChunkedEncodingError,
                aiohttp.ClientConnectionError,
                aiohttp.ClientPayloadError,
                asyncio.TimeoutError,  # fsspec's FSTimeoutError derives from it
            ),
        ):
            return f"no answer ({type(link).__name__})"
    return None
