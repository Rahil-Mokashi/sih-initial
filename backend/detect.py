"""
Running the slick detector on one uploaded tile, and the stored examples.

Uploads are untrusted, so in order: the body is counted as it arrives, the
file type is read from its first bytes, and the pixel count is read from the
header before any pixels are decoded. GDAL can open formats that point at
other files or URLs, so only its GeoTIFF driver is allowed.
"""

from __future__ import annotations

import base64
import io
import json
import os
import threading
import warnings
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath

import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from detection.preprocess import EXPECTED_DB_RANGE, lee_filter, normalize_db_per_channel

REPO_ROOT = Path(__file__).resolve().parent.parent
GALLERY_DIR = REPO_ROOT / "web" / "public" / "demo"
TILE = 512
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_PIXELS = 40_000_000

# The one checkpoint with measured results (checkpoints/baseline_epoch39/
# MANIFEST.json). Later files in data/processed/checkpoints/ were never
# evaluated. Override with DETECTION_CHECKPOINT.
CHECKPOINT = Path(os.environ.get(
    "DETECTION_CHECKPOINT",
    str(REPO_ROOT / "checkpoints" / "baseline_epoch39" / "unet_resnet18_epoch39.pt"),
))

router = APIRouter()


class UploadLimit:
    """Stops reading a /api/detect body once it passes the limit, whatever its
    Content-Length claims."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] != "/api/detect":
            return await self.app(scope, receive, send)
        limit = MAX_UPLOAD_BYTES + 64 * 1024  # room for the multipart wrapper
        seen, answered = 0, False

        async def counted():
            nonlocal seen
            message = await receive()
            seen += len(message.get("body", b""))
            if seen > limit:
                raise _BodyTooLarge
            return message

        async def reply(message):
            # The form parser turns our exception into its own 400; answer 413 instead.
            nonlocal answered
            if seen > limit and not answered:
                return
            answered = True
            await send(message)

        try:
            await self.app(scope, counted, reply)
        except _BodyTooLarge:
            pass
        if seen > limit and not answered:
            error = too_large()
            await JSONResponse({"detail": error.detail}, status_code=413)(scope, receive, send)


class _BodyTooLarge(Exception):
    pass


def too_large() -> HTTPException:
    return HTTPException(413, f"The file is over the {MAX_UPLOAD_BYTES // 1024 // 1024} MB limit")


# --- checkpoint settings ----------------------------------------------------

@dataclass
class CheckpointConfig:
    """How a checkpoint expects its input. Defaults are the epoch-39 setup."""
    bands: list[int] = field(default_factory=lambda: [1])
    ranges: list[tuple[float, float]] = field(default_factory=lambda: [EXPECTED_DB_RANGE])
    threshold: float = 0.35  # best threshold in that checkpoint's MANIFEST.json


def load_config(checkpoint: Path) -> CheckpointConfig:
    """Reads an optional <checkpoint>.json beside the weights:
    {"bands": [2], "normalization_db": [[-30.0, -10.0]], "threshold": 0.35}
    A checkpoint trained on Band 2 needs one, or it would be fed Band 1."""
    sidecar = checkpoint.with_suffix(".json")
    if not sidecar.exists():
        return CheckpointConfig()
    try:
        raw = json.loads(sidecar.read_text(encoding="utf-8"))
        cfg = CheckpointConfig()
        if "bands" in raw:
            cfg.bands = [int(b) for b in raw["bands"]]
        if "normalization_db" in raw:
            cfg.ranges = [(float(lo), float(hi)) for lo, hi in raw["normalization_db"]]
        cfg.threshold = float(raw.get("threshold", cfg.threshold))
        ok = (cfg.bands and min(cfg.bands) >= 1 and len(cfg.ranges) in (1, len(cfg.bands))
              and all(lo < hi for lo, hi in cfg.ranges) and 0 < cfg.threshold < 1)
    except (ValueError, TypeError, AttributeError):
        ok = False
    if not ok:
        raise HTTPException(503, f"{sidecar.name} beside the checkpoint is not valid")
    return cfg


# --- decoding ---------------------------------------------------------------

def _check_size(width: int, height: int) -> None:
    if width * height > MAX_PIXELS:
        raise HTTPException(413, f"The image is {width} x {height}; the limit is {MAX_PIXELS // 1_000_000} million pixels")


def decode_upload(raw: bytes, cfg: CheckpointConfig) -> tuple[np.ndarray, str]:
    """(bands, height, width) in dB, and how the values were obtained."""
    if raw[:4] in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"):
        return _decode_tiff(raw, cfg)
    if raw[:8] == b"\x89PNG\r\n\x1a\n" or raw[:3] == b"\xff\xd8\xff":
        if cfg.bands != [1]:
            raise HTTPException(422, f"This checkpoint needs band {_list(cfg.bands)} of a GeoTIFF; a PNG or JPG has no radar bands")
        return _decode_picture(raw)[None], "generic_image_best_effort"
    raise HTTPException(415, "Upload a GeoTIFF, PNG or JPG")


def _list(bands: list[int]) -> str:
    return " and ".join(map(str, bands))


def _decode_tiff(raw: bytes, cfg: CheckpointConfig) -> tuple[np.ndarray, str]:
    from rasterio.errors import NotGeoreferencedWarning, RasterioError
    from rasterio.io import MemoryFile

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NotGeoreferencedWarning)
            with MemoryFile(raw) as mem, mem.open(driver="GTiff") as src:
                _check_size(src.width, src.height)
                if max(cfg.bands) > src.count:
                    raise HTTPException(
                        422, f"This checkpoint needs band {_list(cfg.bands)}; the file has {src.count}")
                dtype = np.dtype(src.dtypes[0])
                arr = src.read(cfg.bands).astype(np.float32)
    except RasterioError:
        raise HTTPException(422, "The GeoTIFF could not be read; it may be damaged") from None

    if not np.isfinite(arr).any():
        raise HTTPException(422, "The GeoTIFF has no usable values")
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)  # 0 dB is this dataset's nodata value
    # The dataset's calibrated tiles are float dB. Whole-number files hold
    # display brightness instead, so stretch those onto the dB range.
    if dtype.kind == "f":
        return arr, "geotiff_dB"
    return _to_db(arr, float(np.iinfo(dtype).max)), "generic_image_best_effort"


def _decode_picture(raw: bytes) -> np.ndarray:
    from PIL import Image

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)  # MAX_PIXELS is stricter
            with Image.open(io.BytesIO(raw), formats=("PNG", "JPEG")) as img:
                _check_size(*img.size)
                return _to_db(np.asarray(img.convert("L"), dtype=np.float32), 255.0)
    except Image.DecompressionBombError:
        raise HTTPException(413, f"The image is over {MAX_PIXELS // 1_000_000} million pixels") from None
    except (OSError, SyntaxError, ValueError):
        raise HTTPException(422, "The image could not be read; it may be damaged") from None


def _to_db(arr: np.ndarray, top: float) -> np.ndarray:
    lo, hi = EXPECTED_DB_RANGE
    return lo + arr / top * (hi - lo)


# --- inference --------------------------------------------------------------

_job = threading.Lock()  # one tile at a time: the model is the memory hog
_model: dict[str, tuple] = {}


def _run_model(tile: np.ndarray, cfg: CheckpointConfig) -> np.ndarray:
    try:
        import torch
        from detection.inference import load_model_for_inference, predict_probs
    except ImportError:
        raise HTTPException(503, "PyTorch is not installed here, so the model cannot run") from None

    key = str(CHECKPOINT)
    if key not in _model:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _model.clear()
        _model[key] = (load_model_for_inference(CHECKPOINT, device, in_channels=len(cfg.bands)), device)
    model, device = _model[key]
    return predict_probs(model, tile, device, normalize_fn=lambda a: normalize_db_per_channel(a, cfg.ranges))


def adapt_geometry(g: dict | None) -> dict | None:
    """characterize_mask() uses snake_case; the React app uses camelCase."""
    if g is None:
        return None
    return {
        "areaPx": g["area_px"],
        "lengthPx": g["length_px"],
        "widthPx": g["width_px"],
        "orientationDeg": g["orientation_deg"],
        "elongation": g["elongation"],
        "connectedComponents": g["n_components"],
    }


def _overlay_png(gray: np.ndarray, mask: np.ndarray) -> bytes:
    from PIL import Image

    rgb = np.repeat((np.clip(gray, 0, 1) * 255)[..., None], 3, axis=-1)
    alpha = 0.55 * (mask > 0)[..., None]
    out = rgb * (1 - alpha) + np.array([244, 185, 90]) * alpha
    buf = io.BytesIO()
    Image.fromarray(out.astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


NOTES = {
    "geotiff_dB": "Read as calibrated radar values in dB, the format the model was trained on.",
    "generic_image_best_effort": (
        "Not a calibrated radar file. Its brightness was stretched onto the model's input range, "
        "so treat the result as a rough demonstration."
    ),
}


@router.post("/api/detect")
def detect(file: UploadFile = File(...)):
    # A plain `def`, so FastAPI runs it in a worker thread and other requests
    # keep being answered.
    raw = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise too_large()
    cfg = load_config(CHECKPOINT)
    arr, input_format = decode_upload(raw, cfg)
    if not CHECKPOINT.exists():
        raise HTTPException(503, "There is no detection checkpoint on this machine, so the model cannot run")

    import cv2
    from detection.geometry import characterize_mask

    height, width = arr.shape[1:]
    if (height, width) != (TILE, TILE):
        arr = np.stack([cv2.resize(b, (TILE, TILE), interpolation=cv2.INTER_AREA) for b in arr])
    with _job:
        probs = _run_model(arr if len(cfg.bands) > 1 else arr[0], cfg)
    mask = (probs > cfg.threshold).astype(np.float32)
    shown = normalize_db_per_channel(lee_filter(arr[0]), cfg.ranges[:1])
    return {
        "overlayPngBase64": base64.b64encode(_overlay_png(shown, mask)).decode("ascii"),
        "geometry": adapt_geometry(characterize_mask(mask)),
        "checkpoint": CHECKPOINT.name,
        "threshold": cfg.threshold,
        "inputFormat": input_format,
        "resizedTo": [TILE, TILE],
        "originalSize": [width, height],
        "note": NOTES[input_format],
    }


# --- stored examples --------------------------------------------------------

def _gallery_entries() -> list[dict]:
    path = GALLERY_DIR / "summary.json"
    return json.loads(path.read_text(encoding="utf-8"))["images"] if path.exists() else []


@router.get("/api/detection/gallery")
def gallery():
    """Ten stored predictions. The original file paths are left out: they
    point at folders on the training machine."""
    return {
        "canUpload": CHECKPOINT.exists(),
        "maxUploadMb": MAX_UPLOAD_BYTES // 1024 // 1024,
        "selection": (
            "Not a fair sample. The oil tiles were picked for large slicks, and the lookalike and clean-ocean "
            "tiles were picked because the model did worst on them."
        ),
        "tiles": [
            {
                "id": e["image_id"], "label": e["label"], "threshold": e["threshold"],
                "iou": e["iou"], "precision": e["precision"], "recall": e["recall"],
                "predictedOilPct": e["predicted_oil_pct"], "trueOilPct": e["true_oil_pct"],
                "sourceName": PureWindowsPath(e["source_image"]).name,
                "images": {k: f"/api/detection/gallery/{e['image_id']}/{k}.png" for k in ("raw", "gt", "pred")},
            }
            for e in _gallery_entries()
        ],
    }


@router.get("/api/detection/gallery/{tile_id}/{kind}.png")
def gallery_image(tile_id: str, kind: str):
    if kind not in ("raw", "gt", "pred") or tile_id not in {e["image_id"] for e in _gallery_entries()}:
        raise HTTPException(404, "No such example")
    return FileResponse(GALLERY_DIR / f"{tile_id}_{kind}.png")
