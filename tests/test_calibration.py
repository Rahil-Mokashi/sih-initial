"""Tests for src/live/calibration.py's Sentinel-1 GRD DN -> Sigma0-dB calibration."""

import numpy as np
import pytest

from live.calibration import build_sigma_nought_grid, calibrate_to_sigma0_db, parse_calibration_vectors

CALIBRATION_XML = """<?xml version="1.0" encoding="UTF-8"?>
<calibration>
  <calibrationVectorList count="3">
    <calibrationVector>
      <line>0</line>
      <pixel count="4">0 10 20 30</pixel>
      <sigmaNought count="4">100.0 100.0 100.0 100.0</sigmaNought>
    </calibrationVector>
    <calibrationVector>
      <line>10</line>
      <pixel count="4">0 10 20 30</pixel>
      <sigmaNought count="4">200.0 200.0 200.0 200.0</sigmaNought>
    </calibrationVector>
    <calibrationVector>
      <line>20</line>
      <pixel count="4">0 10 20 30</pixel>
      <sigmaNought count="4">300.0 300.0 300.0 300.0</sigmaNought>
    </calibrationVector>
  </calibrationVectorList>
</calibration>
"""

MISMATCHED_PIXELS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<calibration>
  <calibrationVectorList count="2">
    <calibrationVector>
      <line>0</line>
      <pixel count="3">0 10 20</pixel>
      <sigmaNought count="3">100.0 100.0 100.0</sigmaNought>
    </calibrationVector>
    <calibrationVector>
      <line>10</line>
      <pixel count="3">0 15 30</pixel>
      <sigmaNought count="3">200.0 200.0 200.0</sigmaNought>
    </calibrationVector>
  </calibrationVectorList>
</calibration>
"""


@pytest.fixture
def calibration_xml_path(tmp_path):
    p = tmp_path / "calibration-vv-iw1.xml"
    p.write_text(CALIBRATION_XML)
    return p


def test_parse_calibration_vectors_reads_real_shape(calibration_xml_path):
    lines, pixels, sigma_grid = parse_calibration_vectors(calibration_xml_path)
    assert list(lines) == [0, 10, 20]
    assert list(pixels) == [0, 10, 20, 30]
    assert sigma_grid.shape == (3, 4)
    assert sigma_grid[1, 0] == 200.0


def test_parse_calibration_vectors_rejects_non_regular_grid(tmp_path):
    p = tmp_path / "calibration-bad.xml"
    p.write_text(MISMATCHED_PIXELS_XML)
    with pytest.raises(ValueError, match="regular grid"):
        parse_calibration_vectors(p)


def test_sigma_nought_grid_matches_known_values_at_grid_points(calibration_xml_path):
    lines, pixels, sigma_grid = parse_calibration_vectors(calibration_xml_path)
    grid = build_sigma_nought_grid(lines, pixels, sigma_grid, shape=(21, 31))
    # Exactly at real LUT sample points, interpolation should reproduce the
    # LUT value exactly (not just approximately).
    assert grid[0, 0] == pytest.approx(100.0)
    assert grid[10, 0] == pytest.approx(200.0)
    assert grid[20, 0] == pytest.approx(300.0)
    # Halfway between line 0 and line 10 (both constant across pixel/range),
    # linear interpolation should land exactly halfway.
    assert grid[5, 0] == pytest.approx(150.0)


def test_calibrate_to_sigma0_db_matches_hand_computed_formula():
    # sigma0 = DN^2 / A^2 -- pick DN=A so sigma0=1 (linear) -> 0 dB exactly.
    dn = np.array([[100.0, 200.0]])
    sigma_nought = np.array([[100.0, 100.0]])
    result = calibrate_to_sigma0_db(dn, sigma_nought)
    assert result[0, 0] == pytest.approx(0.0, abs=1e-5)
    # DN=200, A=100 -> sigma0 = 4 -> 10*log10(4) ~= 6.0206 dB
    assert result[0, 1] == pytest.approx(10.0 * np.log10(4.0), abs=1e-5)


def test_calibrate_to_sigma0_db_handles_zero_dn_without_inf_or_nan():
    dn = np.array([[0.0]])
    sigma_nought = np.array([[100.0]])
    result = calibrate_to_sigma0_db(dn, sigma_nought)
    assert np.isfinite(result).all()
