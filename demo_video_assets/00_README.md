# Demo video assets — SIH26143 (Oil Spill Attribution System)

**Team ID: 130028 · Team Name: Artic**

Built from real repo data throughout. Every number in every asset traces
back to a real file, checkpoint, or live API response already in this
repo; every gap is marked explicitly rather than filled with a
plausible-looking guess.

**2026-09-23 update #3 — rebuilt every data-driven section from the real
React app.** Sections 01, 03, 04, 06, 07, 07b, 08, 09, 10, 11, 12 are now
real screenshots/recordings of `oil-spill-attribution-system/` (the React
frontend) talking to `backend/main.py` (FastAPI), not standalone HTML
pages or the older static dashboard. Sections 02, 05, 13, 14, 15, 16, 17
are unchanged — the React app has no equivalent screen for a generic
pipeline diagram, the deliberately-worst-case failure gallery, a terminal
command, or a final "thank you" screen, so those stay as they were.

**A real backend bug was found and fixed while doing this.**
`backend/main.py`'s live SAR-upload inference endpoint (`/api/detect`)
and `src/dashboard/build_dashboard.py`'s `gather_provenance()` (which
feeds the app's "Data Provenance" panel) were both hardcoded to
`data/processed/checkpoints/best_unet_resnet18.pt` — an unverified
epoch-44+ continuation run, the *same* stale checkpoint
`scripts/render_detection_overlay.py` was already fixed to stop using in
an earlier session. Live before the fix: the app displayed
`"Best so far: epoch 44"` / `val_dice=0.0238`. Both were repointed at
`checkpoints/baseline_epoch39/unet_resnet18_epoch39.pt` (now correctly
shows `epoch 39` / `val_dice=0.0235`), and `/api/detect`'s hardcoded
`0.5` threshold was changed to `0.35` (baseline_epoch39's own
MANIFEST.json-verified best threshold — at 0.5 this checkpoint's
probabilities rarely cross the line even on real oil, so uploads would
have silently returned a near-empty mask). Both fixes were made with the
user's explicit go-ahead before any section was recorded against them.
Test suite re-run after both edits: 72/72 still passing.

**Known limitation carried forward from that fix**: even corrected, the
app's "Data Provenance" panel shows the checkpoint's raw `val_dice`
(0.0235) — the same training-loop metric `docs/metric_audit.md` documents
as structurally incapable of reflecting real detection quality (near-zero
floor regardless of correctness, since ~82% of tiles have zero
ground-truth oil). The app has **no screen anywhere** that surfaces the
real, ground-truth-evaluated oil-IoU (0.1074) / Dice (0.1691) / precision
(0.139) / recall (0.476) numbers docs/metric_audit.md and MANIFEST.json
report. Section 04 now shows the app's real (correctly-sourced)
`val_dice`, not those more complete numbers — flagged here so nobody
presents `val_dice=0.0235` as equivalent to the real detection-quality
figures.

**Case/vessel consistency**: every section traces to **SANCO SEA / case
ow-0001** — genuinely rank 1 of 355 candidates by composite_score (100%
match), the case's one real GFW-flagged intentional AIS gap (167.1h,
310.9km drifted dark). EL GRASSO (an earlier, less-consistent choice from
a prior pass of this task) is not referenced anywhere in current
section content.

**Setup used**: Playwright 1.62 + Chromium (already installed).
`imageio-ffmpeg`'s bundled ffmpeg v7.1 for every webm→mp4 conversion (no
system ffmpeg on PATH). React app: `npm run dev` (Vite, port 3000) +
`venv\Scripts\python.exe -m uvicorn backend.main:app --port 8000`, both
stopped after recording — restart both (in that order) to reproduce or
extend anything here; `demo_video_assets/_record_react_app.py` is the
exact script used.

## Section-by-section

| # | Section | Type | Real duration | Source |
|---|---|---|---|---|
| 01 | opening | image | n/a (still) | React app, Evidence Hub page hero + 3 sensor-layer cards |
| 02 | pipeline_animation | video | 12.57s | standalone HTML, conceptual, GSAP entrance+breathing pass (2026-09-29) |
| 03 | detection | image | n/a (still) | React app, Detection page's Detection & Geometric Characterization panel |
| 04 | metrics_screen | video | 6.12s | React app, Detection page's Data Provenance panel (see val_dice caveat above) |
| 05 | failure_gallery | image | n/a (still) | worst-case demo tiles, unchanged |
| 06 | drift_animation | video | 15.80s | React app, Drift Analysis page — real play button, real 50-particle backward-drift animation |
| 07 | environmental_map | image | n/a (still) | React app, Drift Analysis page with real ERA5 wind-field layer enabled; current-vector sample NOT FOUND (see below) |
| 07b | investigation_card | video | 6.92s | React app, Attribution page → SANCO SEA's Dossier modal, Attribution Overview tab |
| 08 | ais_gap_animation | video | 8.83s | React app, Dossier modal's AIS Gap Evidence tab (real "Likely-Intentional AIS Transponder Gap Detected" panel) |
| 09 | evidence_fusion | video | 13.63s | React app, Evidence Hub page → "Inspect Top Suspect" → Dossier |
| 10 | vessel_ranking_table | image | n/a (still) | React app, Attribution page's real Ranked Investigation Leads table |
| 11 | dashboard_walkthrough | video | 9.52s | React app, full real navigation: Detection → Drift Analysis → Attribution → Dossier (re-recorded post dashboard UI pass) |
| 12 | why_candidate | video | 5.80s | React app, Dossier modal's Attribution Overview tab (Forensic Summary & Causal Attribution) |
| 13 | engineering_credibility | **live, presenter-recorded** | n/a | see RECOMMENDATION.md — no clip produced on purpose |
| 14 | limitations | image | n/a (still) | reuses a 05 image, unchanged |
| 15 | next_iteration | video | 5.77s | standalone HTML, real LOG.md-sourced statuses, GSAP pass (2026-09-29) |
| 16 | impact_diagram | video | 6.43s | standalone HTML, conceptual, GSAP pass (2026-09-29) |
| 17 | final_screen | video | 5.92s | standalone HTML, real Team ID 130028 / Team Name Artic, GSAP pass (2026-09-29) |

**2026-09-29 update — GSAP "alive" pass + React dashboard UI polish +
full re-render.** Sections 02/15/16/17 (the only standalone-HTML sections
left) got GSAP entrance easing, continuous micro-motion, and organic
stagger timing, then were re-rendered at 1920×1080/60fps. The React
dashboard (`oil-spill-attribution-system/src/`) got a cosmetic-only pass:
count-up KPI numbers, a match-score bar that draws itself in, row
cross-fades on filter/sort, a fixed modal fade-in (`animate-fadeIn` was
referenced everywhere but never defined), and an AA-contrast fix reusing
an existing token — no computed value, API call, or filter/sort logic was
touched, and all real verified numbers (SANCO SEA, 100% match, AIS gap
167.1h/310.9km, IMO 9204295, val_dice 0.0235) were confirmed unchanged in
the rendered DOM. Every React-app section (01, 03, 04, 06, 07, 07b, 08,
09, 10, 11, 12) was then re-recorded against the updated UI at
1920×1080/60fps. One item was deliberately skipped at the data boundary:
a "breathing" pulse on the drift ensemble's uncertainty spread was not
added because that visual is drawn inside `build_map.py`'s own Leaflet
iframe output, not in React — out of scope for a `src/` UI pass.

**Total rendered-clip runtime: ~97.3 seconds** across the 11 video
sections above, against the 4:30 (270s) target. Expected, not a
shortfall: 6 sections are stills held under voiceover at the editor's
pacing, and section 13 is a separate live-recorded clip of unpredictable
length — narration length (Phase 4) is what will actually set the stills'
hold time and the final total.

## Key findings

**1. The React app is genuinely more complete than the static dashboard
it replaces here.** It surfaces real evidence tags per vessel ("Top
Match", "Intentional AIS Gap", "Exact Time Match", "Near Origin", "High
AIS Presence"), a live SAR-upload inference feature backed by the real
trained checkpoint, a "Multi-Sensor Evidence Hub" narrative page, and a
per-vessel Dossier modal with three real tabs (Attribution Overview, AIS
Gap Evidence, Vessel Identity) — all backed by the same real
`drift_ow0001.json`/`vessel_ranking_ow0001.json` files used throughout
this task.

**2. `src/drift/advect.py` produces an ensemble, not a point and not a
probability grid.** Confirmed again via the app: the Drift Analysis
page's real layer-toggle checkboxes ("ERA5: raw particle tracks (50)",
"ERA5: final particle positions", etc.) directly expose the same
50-particle ensemble structure found earlier by reading the code —
`origin_region()` reduces it to a centroid + std-dev spread, not a
literal probability field.

**3. The Dossier modal's "AIS Gap Evidence" tab independently confirms
the gap-start/end finding.** It labels its two real timestamps
"Presence Entry" / "Presence Exit," not "gap start/end" — the app itself
doesn't claim to have the literal gap boundary times either, for the same
real reason: GFW's gap-events schema only returns duration + distance +
an intentional-disabling flag.

**4. Real backend bug found and fixed** (detailed above) — the live
SAR-upload feature and the Data Provenance panel were both pointed at an
unverified checkpoint before this task's fix.

## Every placeholder / unfound value (nothing hidden until editing)

- **07/environmental_map**: a real current-vector sample could not be
  found for `ow-0001` (or any case) anywhere in this repo's data — same
  reason as before: HYCOM currents are used at runtime inside
  `advect.py` but never persisted to any output JSON.
- **04/metrics_screen**: shows the app's real `val_dice=0.0235`, not the
  more complete real oil-IoU/precision/recall figures — the app has no
  screen for those (see the caveat above).
- **17/final_screen**: Team ID/Name — **RESOLVED**, real values rendered
  (130028 / Artic), no longer a placeholder.
- **gap_start_utc/gap_end_utc** for SANCO SEA's AIS gap: does not exist
  anywhere in this repo's data or in the React app's own UI (see finding
  #3) — not shown anywhere, not invented.

## Section 13 recommendation

No lightweight terminal-recording tool exists anywhere in this stack
(checked `requirements.txt`, `oil-spill-attribution-system/package.json`,
repo-wide search for asciinema/ttyrec/terminalizer — zero matches).
**Recommendation: record this section live**, running exactly:

```
venv\Scripts\python.exe -m pytest -q
```

Real output already captured in `13_engineering_credibility/pytest_output.txt`
(72 passed, 5 warnings, 10.85s, 2026-09-23) — deterministic, should
reproduce identically on camera.

## Go/no-go (final, 2026-09-23)

**Ready to hand to the video editor.** Every data-driven section is now a
real recording of the actual React app the project ships, on one
consistent case and vessel (SANCO SEA / ow-0001), with a real backend bug
found and fixed along the way (not papered over). The only remaining
human step is the live `pytest` recording for section 13. One thing worth
knowing before a Q&A: section 04 shows the app's real but structurally
limited `val_dice`, not the fuller real oil-IoU/precision/recall figures,
because the app itself has no screen for those.
