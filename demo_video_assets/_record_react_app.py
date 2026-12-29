"""
Records/screenshots the real React app (oil-spill-attribution-system/ +
backend/main.py) for sections 01, 03, 04, 06, 07, 07b, 08, 09, 10, 11, 12.
Scratch/build script for this task, not a project dependency.

Prerequisites (start both, separately, before running this):
    venv\\Scripts\\python.exe -m uvicorn backend.main:app --port 8000
    cd oil-spill-attribution-system && npm run dev   (serves on :3000)

Both must be running against the FIXED checkpoint path (see the
2026-09-23 edits to backend/main.py's DETECTION_CHECKPOINT default and
src/dashboard/build_dashboard.py's gather_provenance() -- both were
pointed at a stale, unverified epoch-44+ checkpoint and are now pointed
at the validated checkpoints/baseline_epoch39/).
"""
import shutil
import subprocess
from pathlib import Path

from playwright.sync_api import sync_playwright
import imageio_ffmpeg

ROOT = Path(r"D:\sih26143-oil-spill-attribution\demo_video_assets")
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
URL = "http://localhost:3000/"


def to_mp4(webm: Path, mp4: Path) -> bool:
    cmd = [FFMPEG, "-y", "-i", str(webm), "-r", "60", "-c:v", "libx264", "-preset", "slow",
           "-crf", "16", "-pix_fmt", "yuv420p", "-vf", "scale=1920:1080", str(mp4)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        print("ffmpeg FAILED:", p.stderr[-400:])
    return p.returncode == 0


def record_video(browser, section: str, nav_fn, hold_ms: int):
    sec_dir = ROOT / section
    video_dir = sec_dir / "_rawvideo"
    if video_dir.exists():
        shutil.rmtree(video_dir)
    video_dir.mkdir(parents=True)
    context = browser.new_context(record_video_dir=str(video_dir),
                                   record_video_size={"width": 1920, "height": 1080},
                                   viewport={"width": 1920, "height": 1080})
    page = context.new_page()
    page.goto(URL)
    page.wait_for_selector("button:has-text('OW-0001')")
    page.click("button:has-text('OW-0001')")
    page.wait_for_timeout(300)
    nav_fn(page)
    page.wait_for_timeout(hold_ms)
    page.close()
    context.close()
    webm = sec_dir / "output.webm"
    if webm.exists():
        webm.unlink()
    shutil.move(str(next(video_dir.glob("*.webm"))), webm)
    shutil.rmtree(video_dir)
    ok = to_mp4(webm, sec_dir / "output.mp4")
    print(section, "ok" if ok else "FAILED")


def open_sanco_sea_dossier(page):
    page.locator("button:has-text('Attribution'), a:has-text('Attribution')").first.click()
    page.wait_for_selector("text=Ranked Investigation Leads")
    page.locator("tr:has-text('SANCO SEA') >> text=Dossier").first.click()
    page.wait_for_selector("text=Forensic Summary & Causal Attribution")


def nav_04(page):
    page.locator("button:has-text('Detection'), a:has-text('Detection')").first.click()
    page.wait_for_selector("text=Data Provenance & Pipeline Integrity")
    page.wait_for_timeout(400)
    page.locator("main").evaluate("el => el.scrollTo({top: el.scrollHeight, behavior: 'smooth'})")
    page.wait_for_selector("text=Detection Model")
    page.wait_for_timeout(500)


def nav_06(page):
    page.locator("button:has-text('Drift Analysis'), a:has-text('Drift Analysis')").first.click()
    page.wait_for_selector("iframe[title='Drift map for OW-0001']")
    frame = page.frame_locator("iframe[title='Drift map for OW-0001']")
    frame.locator("button[title='Play/pause backward-drift animation']").click(force=True)


def nav_07b(page):
    open_sanco_sea_dossier(page)


def nav_08(page):
    open_sanco_sea_dossier(page)
    page.locator("text=AIS Gap Evidence").click()
    page.wait_for_selector("text=Likely-Intentional AIS Transponder Gap Detected")


def nav_09(page):
    page.locator("button:has-text('Evidence Hub'), a:has-text('Evidence Hub')").first.click()
    page.wait_for_selector("text=Multi-Sensor Evidence Hub")
    page.wait_for_timeout(600)
    page.locator("text=Chronological Chain of Custody").scroll_into_view_if_needed()
    page.wait_for_timeout(600)
    page.locator("button:has-text('Inspect Top Suspect')").click(force=True)
    page.wait_for_selector("text=Forensic Summary & Causal Attribution")


def nav_11(page):
    page.locator("button:has-text('Detection'), a:has-text('Detection')").first.click()
    page.wait_for_selector("text=Detection & Geometric Characterization")
    page.wait_for_timeout(1200)
    page.locator("button:has-text('Drift Analysis'), a:has-text('Drift Analysis')").first.click()
    page.wait_for_selector("iframe[title='Drift map for OW-0001']")
    page.wait_for_timeout(1500)
    open_sanco_sea_dossier(page)


def nav_12(page):
    open_sanco_sea_dossier(page)


def take_stills():
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1920, "height": 1080})
        page.goto(URL)
        page.wait_for_selector("button:has-text('OW-0001')")
        page.click("button:has-text('OW-0001')")
        page.wait_for_timeout(500)

        page.locator("button:has-text('Evidence Hub'), a:has-text('Evidence Hub')").first.click()
        page.wait_for_selector("text=Multi-Sensor Evidence Hub")
        page.wait_for_timeout(800)
        page.screenshot(path=str(ROOT / "01_opening" / "opening_screen.png"))

        page.locator("button:has-text('Detection'), a:has-text('Detection')").first.click()
        page.wait_for_selector("text=Detection & Geometric Characterization")
        page.wait_for_timeout(800)
        page.screenshot(path=str(ROOT / "03_detection" / "detection_screen.png"))

        page.locator("button:has-text('Drift Analysis'), a:has-text('Drift Analysis')").first.click()
        page.wait_for_selector("iframe[title='Drift map for OW-0001']")
        frame = page.frame_locator("iframe[title='Drift map for OW-0001']")
        frame.locator("text=ERA5: wind field (256 pts)").click(force=True)
        page.wait_for_timeout(1200)
        page.screenshot(path=str(ROOT / "07_environmental_map" / "environmental_map.png"))

        page.locator("button:has-text('Attribution'), a:has-text('Attribution')").first.click()
        page.wait_for_selector("text=Ranked Investigation Leads")
        page.wait_for_timeout(800)
        page.screenshot(path=str(ROOT / "10_vessel_ranking_table" / "ranking_table.png"))

        browser.close()


def take_videos():
    with sync_playwright() as p:
        browser = p.chromium.launch()
        record_video(browser, "04_metrics_screen", nav_04, 2500)
        record_video(browser, "06_drift_animation", nav_06, 9000)
        record_video(browser, "07b_investigation_card", nav_07b, 3000)
        record_video(browser, "08_ais_gap_animation", nav_08, 3500)
        record_video(browser, "09_evidence_fusion", nav_09, 3000)
        record_video(browser, "11_dashboard_walkthrough", nav_11, 2500)
        record_video(browser, "12_why_candidate", nav_12, 3000)
        browser.close()


if __name__ == "__main__":
    take_stills()
    take_videos()
