"""
Minimal Copernicus Data Space Ecosystem (CDSE) client for the live pipeline
(docs/live_pipeline_plan.md, Section 2) -- OAuth2 token fetch, OData
catalogue search, and product download. No official single Python client
exists for CDSE (see the plan doc's survey); this hand-rolls the three
`requests` calls CDSE's own docs document, matching this project's existing
pattern for external APIs (see src/attribution/gfw_client.py).

Search needs no authentication. Download needs a Bearer token from the
OAuth2 endpoint, obtained with a CDSE account's username/password
(CDSE_USERNAME / CDSE_PASSWORD in .env, see DECISIONS.md "Secrets / .env").
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")

TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
CATALOGUE_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
DOWNLOAD_URL_TEMPLATE = "https://zipper.dataspace.copernicus.eu/odata/v1/Products({product_id})/$value"

CLIENT_ID = "cdse-public"  # CDSE's own public client id for password-grant scripted access


class CDSEError(RuntimeError):
    pass


def _request_with_retries(method: str, url: str, *, max_attempts: int = 4, backoff_seconds: float = 3, **kwargs) -> requests.Response:
    """
    Retries connection-level failures only (DNS resolution, connection
    refused/reset) with a short linear backoff -- real, observed behavior
    during this project's own use: CDSE's own hosts (identity./catalogue./
    zipper.dataspace.copernicus.eu) each transiently failed DNS resolution
    at least once in the same session, resolving cleanly again within
    seconds on retry, not a real outage or credentials problem (see
    LOG.md). Does NOT retry a real HTTP error response (4xx/5xx) -- that's
    a genuine answer from the server (e.g. bad credentials, account not
    set up), not a transient failure, and retrying it would just be noise.
    """
    last_exc: requests.exceptions.ConnectionError | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return requests.request(method, url, **kwargs)
        except requests.exceptions.ConnectionError as e:
            last_exc = e
            if attempt < max_attempts:
                time.sleep(backoff_seconds * attempt)
    raise CDSEError(f"{method} {url} failed after {max_attempts} attempts (connection-level, not an HTTP error): {last_exc}")


def fetch_access_token(username: str | None = None, password: str | None = None) -> str:
    """
    OAuth2 password-grant token fetch. Returns a short-lived Bearer access
    token. Falls back to CDSE_USERNAME/CDSE_PASSWORD from .env when not
    passed explicitly.
    """
    username = username or os.environ.get("CDSE_USERNAME")
    password = password or os.environ.get("CDSE_PASSWORD")
    if not username or not password:
        raise CDSEError("CDSE_USERNAME/CDSE_PASSWORD are not set (see .env / DECISIONS.md 'Secrets / .env').")

    resp = _request_with_retries(
        "POST",
        TOKEN_URL,
        data={
            "client_id": CLIENT_ID,
            "grant_type": "password",
            "username": username,
            "password": password,
        },
        timeout=30,
    )
    if resp.status_code != 200:
        raise CDSEError(f"CDSE token endpoint returned {resp.status_code}: {resp.text[:500]}")
    token = resp.json().get("access_token")
    if not token:
        raise CDSEError(f"CDSE token response had no access_token: {resp.text[:500]}")
    return token


def _bbox_to_polygon_wkt(bbox: tuple[float, float, float, float]) -> str:
    """bbox = (min_lon, min_lat, max_lon, max_lat) -> a closed WKT POLYGON, EPSG:4326."""
    min_lon, min_lat, max_lon, max_lat = bbox
    ring = [
        (min_lon, min_lat), (max_lon, min_lat), (max_lon, max_lat), (min_lon, max_lat), (min_lon, min_lat),
    ]
    coords = ", ".join(f"{lon} {lat}" for lon, lat in ring)
    return f"SRID=4326;POLYGON(({coords}))"


def search_sentinel1_scenes(
    bbox: tuple[float, float, float, float],
    date_range: tuple[str, str],
    product_type: str = "IW_GRDH_1S",
    top: int = 20,
) -> list[dict]:
    """
    OData catalogue search, no auth required. bbox = (min_lon, min_lat,
    max_lon, max_lat), EPSG:4326. date_range = (start, end) as
    'YYYY-MM-DDTHH:MM:SS.000Z' or 'YYYY-MM-DD' (OData accepts either).

    Returns a list of dicts with the fields Step 1/4 of the live pipeline
    plan actually need: id, name, content_date_start, content_date_end,
    footprint (WKT), size_bytes -- not the raw OData response, which also
    carries checksum/eviction-date fields this project has no use for.
    """
    polygon = _bbox_to_polygon_wkt(bbox)
    start, end = date_range
    filter_clause = (
        f"Collection/Name eq 'SENTINEL-1' "
        f"and contains(Name,'{product_type}') "
        f"and OData.CSC.Intersects(area=geography'{polygon}') "
        f"and ContentDate/Start gt {start} "
        f"and ContentDate/Start lt {end}"
    )
    params = {"$filter": filter_clause, "$top": top}

    resp = _request_with_retries("GET", CATALOGUE_URL, params=params, timeout=60)
    if resp.status_code != 200:
        raise CDSEError(f"CDSE catalogue search returned {resp.status_code}: {resp.text[:500]}")

    results = []
    for item in resp.json().get("value", []):
        content_date = item.get("ContentDate", {})
        results.append({
            "id": item.get("Id"),
            "name": item.get("Name"),
            "content_date_start": content_date.get("Start"),
            "content_date_end": content_date.get("End"),
            "footprint": item.get("Footprint"),
            "size_bytes": item.get("ContentLength"),
        })
    return results


def download_product(product_id: str, dest_path: str | Path, token: str, chunk_size: int = 1 << 20) -> Path:
    """
    Streams a product's .zip (SAFE archive) to dest_path. Requires a Bearer
    token from fetch_access_token(). Streamed (not resp.content) since a
    dual-pol Sentinel-1 SAFE archive commonly runs 1-1.6GB (see the live
    pipeline plan's disk-budget section).

    Writes to a `.part` sibling and renames to dest_path only once fully
    written, so a connection failure partway through a multi-GB transfer
    (a real, observed failure mode -- see _request_with_retries) never
    leaves a file AT dest_path for a caller like
    scripts/download_cdse_pilot.py to wrongly treat as a completed
    download on the next run. The initial connection is retried
    automatically; a failure mid-transfer (after headers, during
    iter_content) is not retried/resumed -- re-running the caller re-runs
    this function from byte zero, which is fine for a handful of pilot
    scenes and avoids the added complexity of HTTP range-resume.
    """
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_name(dest_path.name + ".part")

    url = DOWNLOAD_URL_TEMPLATE.format(product_id=product_id)
    headers = {"Authorization": f"Bearer {token}"}

    resp = _request_with_retries("GET", url, headers=headers, stream=True, timeout=300)
    try:
        if resp.status_code != 200:
            raise CDSEError(f"CDSE download returned {resp.status_code} for product {product_id}: {resp.text[:500]}")
        with open(tmp_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
    finally:
        resp.close()

    tmp_path.replace(dest_path)
    return dest_path
