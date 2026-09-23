"""
Render each section's standalone HTML asset to output.webm via Playwright,
then convert to output.mp4 via imageio_ffmpeg. Scratch/build script, not a
project dependency -- lives at the top of demo_video_assets/ for this task
only.
"""
import shutil
import subprocess
from pathlib import Path

from playwright.sync_api import sync_playwright
import imageio_ffmpeg

ROOT = Path(r"D:\sih26143-oil-spill-attribution\demo_video_assets")
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

# (section dir, html filename, wait_ms -- measured from each page's own JS timing, or 4000 for static holds)
JOBS = [
    ("02_pipeline_animation", "pipeline.html", 10600),
    ("04_metrics_screen", "metrics.html", 4000),
    ("06_drift_animation", "drift.html", 9600),
    ("08_ais_gap_animation", "ais_gap.html", 9600),
    ("09_evidence_fusion", "evidence_fusion.html", 11000),
    ("15_next_iteration", "next_iteration.html", 4000),
    ("16_impact_diagram", "impact_diagram.html", 4000),
    ("17_final_screen", "final_screen.html", 4000),
]

results = []

with sync_playwright() as p:
    browser = p.chromium.launch()
    for section, html_name, wait_ms in JOBS:
        sec_dir = ROOT / section
        html_path = (sec_dir / html_name).resolve()
        video_dir = sec_dir / "_rawvideo"
        if video_dir.exists():
            shutil.rmtree(video_dir)
        video_dir.mkdir(parents=True)

        context = browser.new_context(record_video_dir=str(video_dir), record_video_size={"width": 1920, "height": 1080}, viewport={"width": 1920, "height": 1080})
        page = context.new_page()
        page.goto(f"file:///{html_path}".replace("\\", "/"))
        page.wait_for_timeout(wait_ms)
        video_path_obj = page.video
        page.close()
        context.close()
        webm_src = Path(video_path_obj.path())
        webm_dst = sec_dir / "output.webm"
        shutil.move(str(webm_src), str(webm_dst))
        shutil.rmtree(video_dir)

        mp4_dst = sec_dir / "output.mp4"
        cmd = [FFMPEG, "-y", "-i", str(webm_dst), "-c:v", "libx264", "-pix_fmt", "yuv420p",
               "-vf", "scale=1920:1080", str(mp4_dst)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        ok = proc.returncode == 0 and mp4_dst.exists()
        results.append((section, wait_ms, ok, proc.returncode, proc.stderr[-800:] if not ok else ""))
        print(section, "wait_ms=", wait_ms, "ffmpeg_ok=", ok)
    browser.close()

print("\n=== SUMMARY ===")
for r in results:
    print(r[0], "ok" if r[2] else f"FAILED rc={r[3]}")
    if not r[2]:
        print("  stderr tail:", r[4])
