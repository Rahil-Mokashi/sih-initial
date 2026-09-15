"""
Detection mask (pixel space) -> real lon/lat bounding box, using the source
raster's own affine transform. The one missing piece of glue code Step 4 of
docs/live_pipeline_plan.md identifies: nothing in this repo previously read
a raster's affine transform (the Zenodo training tiles carry no real
geotransform at all -- see src/detection/geometry.py's module docstring),
so this has never existed before.

Deliberately narrow: produces exactly the (obj_lon_range, obj_lat_range)
bounding-box shape that src/drift/advect.py's seed_particles_in_bbox()
consumes (see the plan doc's Section 3) -- a bounding box, not a polygon or
mask. Not wired into the live detection->drift flow yet; standalone and
independently testable.

get_scene_transform() below was added after the first real end-to-end
plumbing test (scripts/_live_pipeline_e2e_smoke_test.py) against a real
Wakashio-area Sentinel-1 GRD COG product found that mask_bbox_to_lonlat's
`transform` argument can't just be `rasterio.open(path).transform` for a
real CDSE product the way it can for this repo's other sources: a
Sentinel-1 GRD product ships only sparse ground control points (GCPs), not
a direct geotransform, so `.transform` comes back as the identity matrix
(every "lon/lat" it would produce is actually just the raw pixel row/col).
Every existing test/caller of mask_bbox_to_lonlat predates this finding and
only exercises the direct-transform case (see tests/test_georeference.py).
"""

from __future__ import annotations

import numpy as np
import rasterio
import rasterio.transform
from affine import Affine


def mask_bbox_to_lonlat(
    mask: np.ndarray, transform: Affine
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """
    mask: 2D array (row, col), oil pixels > 0. transform: the affine
    transform of the raster this mask's pixel grid corresponds to (e.g.
    `rasterio.open(path).transform`), mapping (row, col) -> (x, y) in that
    raster's CRS -- assumed EPSG:4326 by the caller (this function applies
    whatever transform it's given; it does not reproject).

    Returns (lon_range, lat_range), each an (min, max) tuple, covering the
    full outer extent of every oil pixel's cell -- not just pixel centers,
    so a single-pixel mask still returns a non-degenerate box the size of
    one ground resolution cell. Returns None if the mask has no positive
    pixels (nothing to bound).
    """
    rows, cols = np.nonzero(np.asarray(mask) > 0)
    if rows.size == 0:
        return None

    row_min, row_max = int(rows.min()), int(rows.max())
    col_min, col_max = int(cols.min()), int(cols.max())

    # Corners of the OUTER edge of the bounding pixels: the upper-left
    # corner of (row_min, col_min) and the upper-left corner of
    # (row_max + 1, col_max + 1) -- i.e. the far edge of the last included
    # pixel, not its center.
    corner_rows = (row_min, row_max + 1)
    corner_cols = (col_min, col_max + 1)
    xs, ys = [], []
    for r in corner_rows:
        for c in corner_cols:
            x, y = rasterio.transform.xy(transform, r, c, offset="ul")
            xs.append(x)
            ys.append(y)

    return (min(xs), max(xs)), (min(ys), max(ys))


def get_scene_transform(src: rasterio.DatasetReader) -> Affine:
    """
    Returns a pixel->lon/lat affine transform usable as mask_bbox_to_lonlat's
    `transform` argument for the full scene `src` is open on.

    Prefers `src.transform` itself when it's a real geotransform. Falls back
    to fitting an approximate affine from `src`'s ground control points
    (`rasterio.transform.from_gcps`) when `src.transform` is the identity
    matrix -- the case for a real Sentinel-1 GRD product (see this module's
    docstring), which carries geolocation only as a sparse GCP list, not a
    direct transform.

    The GCP fallback is a single global first-order affine least-squares fit
    across every GCP, not true orthorectification -- Sentinel-1 GRD
    ground-range geometry isn't perfectly affine (more error near swath
    edges / far range), so this is adequate for a detection mask's bounding
    box at tile granularity, not for precision geolocation. Raises
    ValueError if `src` has neither a real transform nor any GCPs -- there
    would be nothing to build a transform from.
    """
    if not src.transform.is_identity:
        return src.transform

    gcps, _gcp_crs = src.get_gcps()
    if not gcps:
        raise ValueError(
            f"{src.name}: no usable geotransform (identity matrix) and no GCPs either -- "
            "cannot build a pixel->lon/lat transform for this raster"
        )
    return rasterio.transform.from_gcps(gcps)
