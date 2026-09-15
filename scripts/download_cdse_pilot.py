"""
Live pipeline Step 1 (docs/live_pipeline_plan.md): download the 5-scene
Copernicus Data Space Ecosystem (CDSE) pilot batch to
data/raw/copernicus_pilot/.

The 5 scenes were chosen via a real OData search (src/live/cdse_client.py
search_sentinel1_scenes, no auth needed) against the Wakashio oil spill
(MV Wakashio ran aground off Pointe d'Esny, Mauritius on 2020-07-25; the
spill itself began ~2020-08-06) -- a well-documented real event with
published Sentinel-1 SAR analyses, so there's a plausible ground truth to
compare detection output against later. Selected acquisitions bracket
before/during/after the spill: 2020-07-29 (pre-leak baseline, 2 frames),
2020-08-10 (actively spreading, 2 frames), 2020-08-16 (post-peak, 1 frame)
-- 5.17GB total (COG format, smaller than the classic SAFE layout), well
within the ~5-8GB pilot budget. Product IDs/names are pinned in
data/raw/copernicus_pilot/pilot_manifest.json (written by the search
above) rather than re-queried here, so this script is a pure download step.

Requires CDSE_USERNAME/CDSE_PASSWORD in .env (see DECISIONS.md
"Secrets / .env") -- a free account at dataspace.copernicus.eu, not yet
created/populated as of this writing.

Usage:
    venv\\Scripts\\python.exe scripts\\download_cdse_pilot.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from live.cdse_client import CDSEError, download_product, fetch_access_token  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
PILOT_DIR = REPO_ROOT / "data" / "raw" / "copernicus_pilot"
MANIFEST_PATH = PILOT_DIR / "pilot_manifest.json"


def main():
    scenes = json.loads(MANIFEST_PATH.read_text())
    print(f"{len(scenes)} scenes in pilot manifest, "
          f"{sum(s['size_bytes'] for s in scenes) / 1e9:.2f} GB total")

    try:
        token = fetch_access_token()
    except CDSEError as e:
        print(f"\nAuth failed, no scenes downloaded: {e}")
        print("Populate CDSE_USERNAME/CDSE_PASSWORD in .env with a real "
              "dataspace.copernicus.eu account, then re-run.")
        sys.exit(1)

    for scene in scenes:
        dest = PILOT_DIR / f"{scene['name']}.zip"
        if dest.exists():
            print(f"skip (already downloaded): {dest.name}")
            continue
        print(f"downloading {scene['name']} ({scene['size_bytes'] / 1e6:.1f} MB) -> {dest}")
        download_product(scene["id"], dest, token)
        print(f"  done: {dest.stat().st_size / 1e6:.1f} MB on disk")


if __name__ == "__main__":
    main()
