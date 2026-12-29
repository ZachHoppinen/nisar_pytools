"""Search and download NISAR S-band (SSAR) products from ISRO's Bhoonidhi API.

S-band products are not at ASF. ISRO distributes them through Bhoonidhi, which
needs its own account. Credentials are read from ``~/.netrc``::

    machine bhoonidhi-api.nrsc.gov.in login <userId> password <password>

API specification: https://bhoonidhi.nrsc.gov.in/bhoonidhi-api/
"""

from __future__ import annotations

import logging
import netrc
import os
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

import requests
from shapely.geometry import mapping

from nisar_pytools.io.download import validate_h5_thorough
from nisar_pytools.utils.search_validation import validate_aoi, validate_dates

log = logging.getLogger(__name__)

API_HOST = "bhoonidhi-api.nrsc.gov.in"
API = f"https://{API_HOST}"

#: S-band product types; the collection for each is ``NISAR_SSAR_<TYPE>``
SBAND_PRODUCT_TYPES = ("GSLC", "RSLC", "GCOV", "GUNW", "RIFG", "RUNW", "ROFF", "GOFF")

#: the API caps one search page at 500 items
_PAGE_LIMIT = 500

#: access tokens last 1200 s; refresh once one is older than this
_TOKEN_MAX_AGE_S = 900

#: the API asks for a 60 s wait after a rate-limit (429) response
_RATE_LIMIT_WAIT_S = 60


def _login() -> tuple[requests.Session, dict]:
    """Open a session authenticated with the ``~/.netrc`` Bhoonidhi entry.

    Returns the session and a token record holding the user ID, the refresh
    token and the time the access token was issued.
    """
    credentials = netrc.netrc().authenticators(API_HOST)
    if credentials is None:
        raise ValueError(
            f"No ~/.netrc entry for {API_HOST}. Add: "
            f"machine {API_HOST} login <userId> password <password>"
        )
    user_id, _, password = credentials

    session = requests.Session()
    # With trust_env on, requests replaces the bearer header with basic auth
    # built from the netrc entry for this host, and every call returns 401.
    session.trust_env = False

    response = session.post(
        f"{API}/auth/token",
        json={"userId": user_id, "password": password, "grant_type": "password"},
        timeout=60,
    )
    response.raise_for_status()
    token = response.json()
    session.headers["Authorization"] = f"Bearer {token['access_token']}"
    return session, {
        "user_id": user_id,
        "refresh_token": token["refresh_token"],
        "issued": time.monotonic(),
    }


def _refresh_if_stale(session: requests.Session, token: dict) -> None:
    """Swap in a new access token once the current one nears its expiry."""
    if time.monotonic() - token["issued"] < _TOKEN_MAX_AGE_S:
        return
    response = session.post(
        f"{API}/auth/token",
        json={
            "userId": token["user_id"],
            "refresh_token": token["refresh_token"],
            "grant_type": "refresh_token",
        },
        timeout=60,
    )
    response.raise_for_status()
    new_token = response.json()
    session.headers["Authorization"] = f"Bearer {new_token['access_token']}"
    token["refresh_token"] = new_token["refresh_token"]
    token["issued"] = time.monotonic()
    log.debug("Refreshed Bhoonidhi access token")


def _logout(session: requests.Session, token: dict) -> None:
    """End the session so it does not count against the active-session cap."""
    session.post(
        f"{API}/auth/logout",
        headers={"Authorization": f"Bearer {token['refresh_token']}"},
        timeout=60,
    )


def find_nisar_sband(
    aoi,
    start_date: str | datetime,
    end_date: str | datetime,
    product_type: str = "GSLC",
    max_results: int | None = None,
) -> list[str]:
    """Search Bhoonidhi for NISAR S-band product download URLs.

    Parameters
    ----------
    aoi : shapely geometry, list, or dict
        Area of interest in lon/lat, as accepted by :func:`find_nisar`.
    start_date, end_date : str or datetime
        Temporal search bounds (ISO format strings or datetime objects).
    product_type : str
        One of ``"GSLC"``, ``"RSLC"``, ``"GCOV"``, ``"GUNW"``, ``"RIFG"``,
        ``"RUNW"``, ``"ROFF"``, ``"GOFF"``. Default ``"GSLC"``.
    max_results : int, optional
        Stop after this many items have been returned by the search.

    Returns
    -------
    list of str
        Download URLs for :func:`download_sband`, one per product. Products
        Bhoonidhi does not hold on online storage cannot be fetched through
        the API and are left out, with a warning giving their count.
    """
    aoi_geom = validate_aoi(aoi)
    start, end = validate_dates(start_date, end_date)

    pt_upper = product_type.upper()
    if pt_upper not in SBAND_PRODUCT_TYPES:
        raise ValueError(
            f"Unknown product_type '{product_type}'. "
            f"Supported: {sorted(SBAND_PRODUCT_TYPES)}"
        )
    collection = f"NISAR_SSAR_{pt_upper}"

    time_format = "%Y-%m-%dT%H:%M:%SZ"
    body = {
        "collections": [collection],
        "intersects": mapping(aoi_geom),
        "datetime": f"{start.strftime(time_format)}/{end.strftime(time_format)}",
        "limit": _PAGE_LIMIT if max_results is None else min(max_results, _PAGE_LIMIT),
    }

    log.info("Searching Bhoonidhi: collection=%s", collection)
    session, token = _login()
    items: list[dict] = []
    try:
        while True:
            response = session.post(f"{API}/data/search", json=body, timeout=60)
            # The API answers an empty search with 404 rather than an empty list
            if response.status_code == 404:
                break
            response.raise_for_status()
            page = response.json()
            items.extend(page["features"])
            if max_results is not None and len(items) >= max_results:
                items = items[:max_results]
                break

            # Paging: resend our own body with the token from the "next" link.
            # Posting the link's own body back returns a 500 from the server.
            next_links = [link for link in page.get("links", []) if link.get("rel") == "next"]
            if not next_links:
                break
            body["token"] = next_links[0]["body"]["token"]
    finally:
        _logout(session, token)

    online = [item for item in items if item["properties"].get("Online") == "Y"]
    if len(online) < len(items):
        log.warning(
            "%d of %d products are not on online storage and cannot be downloaded "
            "through the API; order them from Bhoonidhi Browse & Order.",
            len(items) - len(online), len(items),
        )

    urls = [
        f"{API}/download?" + urlencode({"id": item["id"], "collection": collection})
        for item in online
    ]
    log.info("Found %d downloadable products", len(urls))
    return urls


def download_sband(
    urls: list[str],
    out_directory: str | Path,
    reprocess: bool = False,
    retries: int = 3,
    timeout: int = 60,
    validate: bool = True,
) -> list[Path]:
    """Download NISAR S-band products from Bhoonidhi, one file at a time.

    Each file is saved as ``<product id>.h5``, the name Bhoonidhi itself
    serves. Data is written to ``<product id>.h5.part`` and renamed on success.
    A transfer that stalls or is interrupted resumes from the partial file with
    an HTTP Range request, on the next attempt or the next call.

    Parameters
    ----------
    urls : list of str
        Download URLs from :func:`find_nisar_sband`.
    out_directory : str or Path
        Directory to save files to. Created if it does not exist.
    reprocess : bool
        If ``True``, re-download files even if they already exist, discarding
        any partial file.
    retries : int
        Number of attempts in a row that may add no data before a file is
        given up on. An attempt that adds data resets the count. Default 3.
    timeout : int
        Request timeout in seconds. Default 60.
    validate : bool
        If ``True`` (default), check each file is a readable NISAR HDF5 and
        discard it if not.

    Returns
    -------
    list of Path
        Paths to the downloaded files, sorted alphabetically. Files that fail
        after all attempts are excluded, with an error logged.
    """
    out_directory = Path(out_directory)
    out_directory.mkdir(parents=True, exist_ok=True)

    session, token = _login()
    downloaded: list[Path] = []
    try:
        for url in urls:
            # The product ID in the URL is the filename stem
            product_id = parse_qs(urlparse(url).query)["id"][0]
            out_path = out_directory / f"{product_id}.h5"
            part_path = out_directory / f"{product_id}.h5.part"

            if reprocess:
                part_path.unlink(missing_ok=True)
            elif out_path.exists() and out_path.stat().st_size > 0:
                log.debug("Skipping (exists): %s", out_path.name)
                downloaded.append(out_path)
                continue

            attempts_without_data = 0
            while attempts_without_data < retries:
                _refresh_if_stale(session, token)
                # Ask only for the bytes the partial file does not hold yet
                bytes_on_disk = part_path.stat().st_size if part_path.exists() else 0
                headers = {"Range": f"bytes={bytes_on_disk}-"} if bytes_on_disk else {}
                try:
                    response = session.get(url, headers=headers, stream=True, timeout=timeout)
                    # 416 means the partial file already holds every byte
                    if response.status_code != 416:
                        response.raise_for_status()
                        # 206 continues the partial file; a plain 200 is the whole
                        # file from byte zero, so the partial file is overwritten
                        write_mode = "ab" if response.status_code == 206 else "wb"
                        with open(part_path, write_mode) as part_file:
                            for chunk in response.iter_content(chunk_size=1024 * 1024):
                                part_file.write(chunk)
                        # Full size is the end of "bytes a-b/total" on a 206 and
                        # the Content-Length on a 200. A short file is kept so
                        # the next attempt resumes it.
                        if response.status_code == 206:
                            full_size = int(response.headers["Content-Range"].rsplit("/", 1)[1])
                        else:
                            full_size = int(response.headers["Content-Length"])
                        if part_path.stat().st_size < full_size:
                            raise OSError("Transfer ended before the full file arrived")
                    if validate and not validate_h5_thorough(part_path):
                        # A bad file cannot be resumed, so start it over
                        part_path.unlink()
                        raise OSError(f"Downloaded file failed validation: {out_path.name}")
                    os.replace(part_path, out_path)
                    log.info("Downloaded: %s", out_path.name)
                    downloaded.append(out_path)
                    break
                except (requests.RequestException, OSError) as error:
                    new_size = part_path.stat().st_size if part_path.exists() else 0
                    attempts_without_data = 0 if new_size > bytes_on_disk else attempts_without_data + 1
                    log.warning(
                        "Download of %s interrupted at %.2f GB: %s",
                        product_id, new_size / 1e9, error,
                    )
                    # Wait out the rate-limit window before the next attempt
                    if attempts_without_data < retries:
                        time.sleep(_RATE_LIMIT_WAIT_S)
            else:
                log.error("Gave up after %d attempts with no new data: %s", retries, product_id)
    finally:
        _logout(session, token)

    return sorted(downloaded)
