"""
Sentinel-1 GRD radiometric calibration: raw digital numbers (DN) ->
calibrated Sigma0 backscatter in dB. Missing entirely from this repo until
now (docs/live_pipeline_plan.md Step 2) -- every existing SAR source
(Zenodo, PANGAEA) arrives pre-calibrated from its provider, but a CDSE
Sentinel-1 GRD SAFE product ships raw DN plus a separate per-product
calibration annotation XML that a consumer is expected to apply.

Implements ESA's own documented Sentinel-1 calibration formula (see
https://sentinel.esa.int/web/sentinel/radiometric-calibration-of-level-1-products):

    sigma0 = DN^2 / A^2
    sigma0_dB = 10 * log10(sigma0)

where A (sigmaNought) is not constant -- it varies smoothly across the
image (mainly with range/incidence angle) and is given only at a sparse
grid of (line, pixel) points in the product's calibration annotation XML
(calibration/calibration-<pol>-<swath>.xml inside the SAFE directory).
Consuming it requires interpolating that sparse LUT up to the full image
resolution before applying the formula per-pixel.

Once sigma0_dB is produced, everything downstream (src/detection/preprocess.py's
lee_filter, tile_image, normalize_db_*, check_calibration) already operates
on calibrated dB and needs zero changes.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator


def parse_calibration_vectors(xml_path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Parses a Sentinel-1 calibration annotation XML's <calibrationVectorList>.

    Each <calibrationVector> gives one azimuth line number plus a row of
    (pixel, sigmaNought) pairs sampled across range -- the same `pixel`
    positions are used for every vector in a real product, so the whole
    list forms one regular (line x pixel) grid, just sparse relative to
    the full-resolution image.

    Returns (lines, pixels, sigma_grid): lines is (L,), pixels is (P,),
    sigma_grid is (L, P) -- sigma_grid[i, j] is the sigmaNought value at
    (lines[i], pixels[j]).
    """
    root = ET.parse(xml_path).getroot()
    lines = []
    pixel_rows = []
    sigma_rows = []
    for vector in root.iter("calibrationVector"):
        lines.append(int(vector.find("line").text))
        pixel_rows.append(np.array([int(x) for x in vector.find("pixel").text.split()]))
        sigma_rows.append(np.array([float(x) for x in vector.find("sigmaNought").text.split()]))

    if not lines:
        raise ValueError(f"no <calibrationVector> entries found in {xml_path}")

    pixels = pixel_rows[0]
    for row in pixel_rows[1:]:
        if not np.array_equal(row, pixels):
            raise ValueError(
                "calibration vectors do not share identical pixel sample points -- "
                "the sparse LUT is not a regular grid, interpolation as written would be wrong"
            )

    return np.array(lines), pixels, np.stack(sigma_rows)


def build_sigma_nought_grid(
    lines: np.ndarray, pixels: np.ndarray, sigma_grid: np.ndarray, shape: tuple[int, int]
) -> np.ndarray:
    """
    Bilinearly interpolates the sparse (lines x pixels) sigmaNought LUT up
    to a full-resolution (shape[0], shape[1]) grid, one value per pixel of
    the actual GRD raster.
    """
    interp = RegularGridInterpolator((lines, pixels), sigma_grid, bounds_error=False, fill_value=None)
    out_rows = np.arange(shape[0])
    out_cols = np.arange(shape[1])
    grid_cols, grid_rows = np.meshgrid(out_cols, out_rows)
    points = np.stack([grid_rows.ravel(), grid_cols.ravel()], axis=-1)
    return interp(points).reshape(shape)


def calibrate_to_sigma0_db(dn: np.ndarray, sigma_nought: np.ndarray) -> np.ndarray:
    """
    Applies sigma0 = DN^2 / A^2, converted to dB. dn and sigma_nought must
    be the same shape (sigma_nought from build_sigma_nought_grid, matching
    the DN raster's own dimensions).

    Zero/near-zero DN (e.g. nodata/edge-of-swath pixels) would make
    log10(0) = -inf; clipped to a floor of 1e-12 in linear sigma0 space
    (-120 dB) instead, comfortably below any real ocean/oil/land
    backscatter value so it stays visually and numerically distinguishable
    as "no signal" without producing -inf/NaN in the output array.
    """
    dn = dn.astype(np.float64)
    sigma_nought = sigma_nought.astype(np.float64)
    sigma0_linear = (dn ** 2) / (sigma_nought ** 2)
    sigma0_linear = np.clip(sigma0_linear, 1e-12, None)
    return (10.0 * np.log10(sigma0_linear)).astype(np.float32)


def calibrate_product(dn: np.ndarray, calibration_xml_path: str | Path) -> np.ndarray:
    """
    End-to-end convenience wrapper: DN array + path to its matching
    calibration-<pol>-<swath>.xml -> calibrated Sigma0-dB array, same
    shape as dn.
    """
    lines, pixels, sigma_grid = parse_calibration_vectors(calibration_xml_path)
    sigma_nought = build_sigma_nought_grid(lines, pixels, sigma_grid, shape=dn.shape)
    return calibrate_to_sigma0_db(dn, sigma_nought)
