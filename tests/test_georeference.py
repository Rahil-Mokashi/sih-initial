"""Tests for src/live/georeference.py's mask -> real lon/lat bbox conversion."""

import numpy as np
import pytest
import rasterio
import rasterio.transform
from rasterio.control import GroundControlPoint
from rasterio.io import MemoryFile

from live.georeference import get_scene_transform, mask_bbox_to_lonlat


def test_empty_mask_returns_none():
    mask = np.zeros((100, 100))
    transform = rasterio.transform.from_bounds(-10.0, -5.0, 10.0, 5.0, 100, 100)
    assert mask_bbox_to_lonlat(mask, transform) is None


def test_full_mask_matches_full_raster_bounds():
    # A raster spanning lon [-10, 10], lat [-5, 5] over a 100x100 grid --
    # a mask covering every pixel should recover the exact full extent.
    west, south, east, north = -10.0, -5.0, 10.0, 5.0
    transform = rasterio.transform.from_bounds(west, south, east, north, 100, 100)
    mask = np.ones((100, 100))

    lon_range, lat_range = mask_bbox_to_lonlat(mask, transform)
    assert lon_range == pytest.approx((west, east))
    assert lat_range == pytest.approx((south, north))


def test_single_pixel_mask_gives_one_cell_sized_box():
    # 10x10 degree raster over a 100x100 grid -> each pixel is 0.1 x 0.1 deg.
    transform = rasterio.transform.from_bounds(0.0, 0.0, 10.0, 10.0, 100, 100)
    mask = np.zeros((100, 100))
    mask[0, 0] = 1  # top-left pixel: row 0 = top (highest lat), col 0 = leftmost (lowest lon)

    lon_range, lat_range = mask_bbox_to_lonlat(mask, transform)
    assert lon_range == pytest.approx((0.0, 0.1))
    assert lat_range == pytest.approx((9.9, 10.0))


def test_bbox_encloses_a_known_sub_region():
    transform = rasterio.transform.from_bounds(0.0, 0.0, 10.0, 10.0, 100, 100)
    mask = np.zeros((100, 100))
    mask[40:60, 20:50] = 1  # rows 40-59 (from the top), cols 20-49

    lon_range, lat_range = mask_bbox_to_lonlat(mask, transform)
    assert lon_range == pytest.approx((2.0, 5.0))
    assert lat_range == pytest.approx((4.0, 6.0))


# --- get_scene_transform: real Sentinel-1 GRD products carry GCPs, not a
# direct geotransform (src.transform comes back as the identity matrix) --
# see georeference.py's module docstring for how this was found. Every test
# above predates that finding and only exercises the direct-transform case,
# so these cover the GCP fallback specifically.

def _memory_raster(width=100, height=100, transform=None, crs=None, gcps=None, gcp_crs=None):
    """A tiny in-memory single-band GeoTIFF for exercising rasterio's own
    transform/GCP handling without needing a real file on disk."""
    memfile = MemoryFile()
    kwargs = dict(driver="GTiff", height=height, width=width, count=1, dtype="uint8")
    if transform is not None:
        kwargs["transform"] = transform
        kwargs["crs"] = crs
    with memfile.open(**kwargs) as dst:
        if gcps is not None:
            dst.gcps = (gcps, gcp_crs)
    return memfile


def test_get_scene_transform_prefers_real_transform_when_present():
    # A raster with a genuine geotransform (the case for every source this
    # repo used before Sentinel-1 GRD) should be returned as-is -- no GCP
    # fallback triggered even if GCPs happen to also be present.
    transform = rasterio.transform.from_bounds(-10.0, -5.0, 10.0, 5.0, 100, 100)
    memfile = _memory_raster(transform=transform, crs="EPSG:4326")
    with memfile.open() as src:
        assert get_scene_transform(src) == transform


def test_get_scene_transform_falls_back_to_gcps_when_identity():
    # Real Sentinel-1 GRD case: src.transform is the identity matrix, and
    # geolocation is only available via GCPs. Four corner GCPs on an exactly
    # affine synthetic grid (lon increases with column, lat decreases with
    # row -- the same orientation a real ascending-node GRD product has).
    gcps = [
        GroundControlPoint(row=0, col=0, x=59.0, y=-19.0),
        GroundControlPoint(row=0, col=99, x=60.0, y=-19.0),
        GroundControlPoint(row=99, col=0, x=59.0, y=-20.0),
        GroundControlPoint(row=99, col=99, x=60.0, y=-20.0),
    ]
    memfile = _memory_raster(gcps=gcps, gcp_crs="EPSG:4326")
    with memfile.open() as src:
        assert src.transform.is_identity  # confirms this is the real-world failure mode being tested
        transform = get_scene_transform(src)

    assert not transform.is_identity
    # The fitted affine should recover each GCP's own known real lon/lat,
    # within a fraction of a pixel, at that GCP's own pixel location -- a
    # sanity check that the fallback produces genuine geographic
    # coordinates, not raw pixel indices. Not exact: rasterio.transform.xy's
    # default pixel-center convention is offset half a pixel from where GDAL
    # placed these GCPs, plus from_gcps is a least-squares fit rather than
    # an exact interpolation.
    pixel_size_deg = 1.0 / 99  # 100x100 grid spanning 1 degree edge-to-edge
    for gcp in gcps:
        lon, lat = rasterio.transform.xy(transform, gcp.row, gcp.col)
        assert lon == pytest.approx(gcp.x, abs=pixel_size_deg)
        assert lat == pytest.approx(gcp.y, abs=pixel_size_deg)


def test_get_scene_transform_raises_with_no_transform_and_no_gcps():
    memfile = _memory_raster()  # no transform, no GCPs -- nothing to georeference from
    with memfile.open() as src:
        assert src.transform.is_identity
        with pytest.raises(ValueError):
            get_scene_transform(src)


def test_mask_bbox_to_lonlat_end_to_end_via_gcp_fallback():
    # The full real-world path: identity-transform raster -> get_scene_transform
    # (GCP fallback) -> mask_bbox_to_lonlat, exactly as
    # scripts/_live_pipeline_e2e_smoke_test.py chains them for a real scene.
    gcps = [
        GroundControlPoint(row=0, col=0, x=59.0, y=-19.0),
        GroundControlPoint(row=0, col=99, x=60.0, y=-19.0),
        GroundControlPoint(row=99, col=0, x=59.0, y=-20.0),
        GroundControlPoint(row=99, col=99, x=60.0, y=-20.0),
    ]
    memfile = _memory_raster(gcps=gcps, gcp_crs="EPSG:4326")
    with memfile.open() as src:
        transform = get_scene_transform(src)

    mask = np.zeros((100, 100))
    mask[40:60, 20:50] = 1

    lon_range, lat_range = mask_bbox_to_lonlat(mask, transform)
    # Sanity bounds, not exact equality: the masked region sits in the
    # western-middle portion of a scene spanning lon [59, 60], lat [-20, -19].
    assert 59.0 <= lon_range[0] < lon_range[1] <= 60.0
    assert -20.0 <= lat_range[0] < lat_range[1] <= -19.0
    assert lon_range == pytest.approx((59.2, 59.5), abs=0.01)
    assert lat_range == pytest.approx((-19.6, -19.4), abs=0.01)
