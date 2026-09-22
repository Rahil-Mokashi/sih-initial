# Session checkpoint — collapse root-cause triage + demo readiness (2026-09-22)

Written mid-task so a fresh session can resume exactly where this one left
off, without re-deriving anything already done. If you are a fresh Claude
session picking this up: read this whole file first, then LOG.md's full
history (Aug 31 audit through Sep 15 commit, plus this file) before touching
anything. Do not re-do work this file says is already done.

## The original task (paraphrased in full so nothing is lost)

Master prompt: "Collapse Root-Cause Triage (Time-Boxed) + Demo Readiness
Pass." Context: `checkpoints/baseline_epoch39` is the only trustworthy
detector (real oil-IoU 0.1074, precision 0.139, recall 0.476). Every
retraining attempt since the Aug-31 presentation audit (biasinit,
curriculum phase1/2, natural_sample, old_norm, posweight1_fullscale,
posweight3, epoch39_replica) collapsed to a near-constant output. Root
cause still open as of the Sep-9/15 LOG.md entries. This is TRIAGE before a
presentation deadline, not open-ended debugging.

**Ground rules (still in force):**
1. Do not start a new FULL-LENGTH training run.
2. Never touch/overwrite/retrain `checkpoints/baseline_epoch39`.
3. Time-box every step; report what you found and stop if a bound is hit.
4. Don't guess — if data doesn't exist, say so explicitly.
5. Report honestly; "still unresolved" is an acceptable outcome.
6. (DONE, see below) Commit/flag untracked logs, push to origin/main.

**Part 1 — Fast Causality Triage** (report required before Part 2):
- 1.1 Environment drift check (epoch-39's env vs. now).
- 1.2 Minimal weight-growth intervention: short, fixed-epoch runs, ONE
  intervention at a time: (a) grad clipping, (b) weight decay, (c) capped/
  lower LR. Compare against epoch-39's own early-epoch val metrics.
- 1.3 Report CONFIRMED/LIKELY/UNPROVEN per finding + an explicit go/no-go
  recommendation on further training before the presentation. Do NOT run a
  full experiment off 1.2's results without stating the recommendation and
  getting confirmation.

**Part 2 — Demo Readiness** (independent, do regardless of Part 1 outcome):
- 2.1 Fix/regenerate the geometry-characterization strip against
  baseline_epoch39; re-enable only if numbers are sane.
- 2.2 Basemap reliability: reload map.html + the main dashboard's Drift
  Reconstruction panel several times, report the failure rate. Don't try
  to fix CartoDB itself.
- 2.3 Demo tile curation: add 2-3 BEST true-positive oil tiles (highest
  real IoU) to `scripts/generate_demo_assets.py`'s output, as an ADDITION
  to the existing deliberately-worst-case lookalike/no_oil set, not a
  replacement. Report the real IoU values.

**Final report required**: Part 1 conclusion + go/no-go, Part 2 status,
final git state, and one clear recommendation on what to present + what to
say if a judge asks "why hasn't detection improved since epoch 39."

## What's already DONE (do not repeat)

**Ground rule 6 (git housekeeping):** committed and pushed the two
untracked logs (`_diag_hycom_coverage_probe.log`,
`_live_pipeline_e2e_full_run_scene2_attempt2.log`) in commit `2501dcb`,
already on `origin/main`.

**Part 1.1 — Environment drift: RULED OUT, decisively.** Checked
`dist-info` install timestamps under `venv/Lib/site-packages/` for torch,
numpy, torchvision, segmentation-models-pytorch, scipy, opencv-python,
scikit-image — every one was installed once on 2026-08-25 and never
touched again (no later mtimes anywhere). `torch==2.6.0+cu124` matches
LOG.md's own Aug-25 record exactly. `requirements.txt` has never pinned
exact versions and has zero version-bump commits in its git history. This
is the literal same venv epoch-39 trained in, byte-identical for every
collapsed run since. Conclusion: CONFIRMED not causal.

**Part 1.2 — in progress, see "IN-FLIGHT WORK" below.** One deviation from
the letter of the prompt, made deliberately and should be reported as such:
intervention (c), 10x-lower LR, was found ALREADY TESTED TWICE in LOG.md
(2026-09-02/3's "scratch: reduced LR" and the later `lr_reduced` run) —
both collapsed identically (drifted toward a different trivial constant
instead of discriminating). Re-running it would waste the time-box, so the
budget was redirected to the two genuinely untested levers: gradient
clipping and weight decay (confirmed via direct code read that NO run in
this project's history, epoch-39 included, has ever used either).

Code change to support this (already made, tests pass 72/72):
`src/detection/train.py::train()` gained an optional `grad_clip_norm:
float | None = None` param (unscales the AMP GradScaler then calls
`torch.nn.utils.clip_grad_norm_` right before the optimizer step; `None` =
exact old behavior for every existing caller). Wired through `train.py`'s
config-driven entrypoint as `config.get("grad_clip_norm")`. `weight_decay`
needed no code change — it was already fully wired, just always left at
0.0 in every prior config.

Two new scratch configs, both isolating exactly ONE variable from
`configs/_scratch_exp01a_natural_sample.yaml` (chosen as the base because
it's the fastest full-pipeline config with an already-confirmed real-IoU
collapse baseline: 0.0799 oil-tiles-only IoU, per LOG.md 2026-09-08 —
i.e. we already know its NO-INTERVENTION result, so the new runs are a
direct, apples-to-apples comparison, not a fresh baseline):
- `configs/_scratch_exp01a_gradclip.yaml` — `grad_clip_norm: 1.0` added,
  everything else identical to natural_sample.
- `configs/_scratch_exp01a_weightdecay.yaml` — `weight_decay: 0.01`
  (was 0.0), everything else identical to natural_sample.

Both are 5 epochs (same budget as natural_sample's own baseline run) so
the comparison is fair.

**Part 2.1 — Geometry strip: FIXED and RE-ENABLED.**
`scripts/render_detection_overlay.py` was pointed at the stale
`data/processed/checkpoints/best_unet_resnet18.pt` (unverified epoch 44+
continuation run) with `predict_mask()`'s default threshold=0.5 — which
this checkpoint's own probabilities rarely cross even on real oil (per
`src/detection/inference.py`'s own docstring), so it was silently
producing a "no detected pixels" artifact that LOOKED like a stale-data
bug but was actually compounded by a wrong threshold too. Fixed: now
points at `checkpoints/baseline_epoch39/unet_resnet18_epoch39.pt` with an
explicit `PRED_THRESHOLD = 0.35` (matching that checkpoint's own
MANIFEST.json-verified best threshold). Regenerated
`data/processed/dashboard/detection_geometry.json` and
`detection_overlay.png` (gitignored, local-only, not lost — just re-run
`venv\Scripts\python.exe scripts\render_detection_overlay.py` if needed
again). Real result: prediction area_px=96,842 (2 components), length
536x171px, elongation 3.15x, IoU=0.3914 on this tile — sane and consistent
with the Detection Overlay panel above it (which reports mean IoU 0.1074
across all oil tiles, 0.286-0.781 range on individual ones; 0.39 fits
comfortably). `src/dashboard/output/index.html`'s `.geo-strip` div: removed
`style="display:none"`, replaced the "no detected pixels" placeholder cell
with the real regenerated numbers, added a note explaining the 2026-09-22
regeneration. Verified visually via headless Edge screenshot — renders
cleanly, no layout break. (`index.html.prelocations_backup` deliberately
left untouched — it's an intentional pre-rollback snapshot, not meant to
stay in sync.)

**Part 2.2 — Basemap: CONFIRMED BROKEN, 100% reproducible right now** —
stronger than the Aug-31 "sometimes flaky" characterization. Direct fetch
of CartoDB's tile CDN (3 different tiles, different z/x/y, different
a/b/c subdomains) — 3/3 returned the "API KEY REQUIRED" watermark PNG, not
real map tiles (HTTP 200 in all cases — it's not a network/downtime
failure, it's an anonymous-tier quota/access issue). In the dark-theme
panels (main dashboard's Drift Reconstruction iframe, standalone
`map.html`) this renders as a blank navy background — the watermark's
near-black tile blends into the CSS background, so 6/6 headless
screenshots showed NO visible basemap detail (not even a visible
watermark). In the light-theme Tile Locations panel it's glaringly
visible (screenshotted, confirmed). Markers/particle tracks/vessel pins
all render correctly regardless of the basemap failure. NOT fixed
(explicitly out of scope — CartoDB's own free-tier issue, not something to
debug). Recommendation for the live demo: the dark-theme panels will look
merely "plain/no basemap" rather than broken, which is the safer failure
mode to walk into if this doesn't resolve itself before presenting.

**Part 2.3 — Demo tile curation: ADDED (not replacing).** New
`select_best_iou_oil_tiles()` function in
`scripts/generate_demo_assets.py` scans EVERY tile of EVERY oil-labeled
val image (not just each image's single highest-oil-fraction tile, which
is what the existing worst-case-adjacent oil selection uses) and keeps the
top 3 by real `tile_metrics()` IoU against ground truth. Refactored the
per-tile render logic into a shared `render_tile()` helper used by both
the original set and this new one, so they're computed identically.
Output already generated and on disk at `web/public/demo/best_iou/`
(separate namespace/dir, own `summary_best_iou.json`) — real, reproducible
results: **IoU 0.821 (best_iou_00_oil_00269), 0.781
(best_iou_01_oil_01222), 0.758 (best_iou_02_oil_00804)**. Existing
worst-case set (`web/public/demo/summary.json` + `demo_*` files) is
untouched. Not wired into any frontend UI yet (web/index.html doesn't
dynamically read summary.json at all — it's a separate, differently-built
page from the React dashboard and the src/dashboard one; wiring this in
was not asked for, only "add a second output set" + "report the IoU
values", both done).

Test suite: 72/72 passing after every edit above (last checked after the
generate_demo_assets.py change).

## IN-FLIGHT WORK — what a fresh session needs to finish

**STATUS AS OF 2026-09-22 ~08:41 IST: training deliberately STOPPED and
fully cleaned up, at the user's explicit request** ("checkpoint the
progress and then kill the processes i will resume later"). This was NOT
a crash — every process was killed cleanly and confirmed gone:

- Killed the entire process tree: the orchestrating bash shell (was
  running the 4-step chain below), both `train.py` processes (gradclip's
  and weightdecay's), all spawned DataLoader worker processes, and the
  diagnostic script processes. Confirmed via `Get-CimInstance
  Win32_Process -Filter "Name='python.exe'"` returning EMPTY and
  `nvidia-smi` showing 0% util / 502MiB (idle baseline, no training
  process holding VRAM).
- **Gotcha hit and worked around while stopping this**: the original chain
  was `cmd1; cmd2; cmd3; cmd4` (newline-separated, no `&&` gating) inside
  one background bash call. Killing the CURRENT step's python.exe process
  did NOT stop the chain — bash just advanced to the next line immediately
  (no success check). Had to walk the process tree with
  `Get-CimInstance ... | Select ProcessId,ParentProcessId,CommandLine` to
  find the actual orchestrating `bash.exe` (was PID 15868 in that
  session, WILL BE DIFFERENT on any relaunch) and kill IT, not just
  each spawned python process one at a time. If you ever need to stop a
  chained background run like this again: find and kill the shell
  process running the `eval '(...)'`, not just the current leaf process.

**Real progress banked (exact, from `metrics.jsonl` — not the stdout-
buffered log file, which lags and should not be trusted for progress):**

- **gradclip: 4 of 5 epochs completed cleanly** before the kill (5th was
  interrupted mid-epoch, no partial epoch recorded — `train.py` only
  writes a checkpoint/metrics line at full-epoch completion, so there's no
  corrupt/partial state to worry about). `best.pt` exists (57.4MB,
  timestamped 08:16, epoch 1's checkpoint — val_dice was HIGHEST at epoch
  1 and declined slightly every epoch after, so best.pt is epoch-1's
  weights, not epoch-4's). Full per-epoch record:
  ```
  epoch 1: val_dice=0.02857  (best so far)
  epoch 2: val_dice=0.02835
  epoch 3: val_dice=0.02778
  epoch 4: val_dice=0.02783
  ```
  Already a meaningful partial signal: val_dice is flat-to-slightly-
  declining across all 4 epochs, the same signature every other collapsed
  run in this investigation shows (no sign of an escape from the trivial-
  constant regime within this budget) — but the oil-vs-no-oil real-
  discrimination diagnostic (step 2 of the chain) was cut off before
  producing output, so this is loss-curve evidence only, not yet the full
  real-IoU/correlation confirmation the rest of this investigation uses.
  **NOT yet a completed intervention test** — resume to at least finish
  epoch 5 and get the diagnostic to run to completion before drawing a
  CONFIRMED/LIKELY conclusion.
- **weightdecay: 0 of 5 epochs — never actually started training.** Only
  `run_manifest.json` exists in its output dir (written before the
  training loop begins); no `best.pt`/`final.pt`/`epochs/` exist. This one
  restarts completely fresh, nothing to resume.

**Exact commands to resume** (re-run in this order; `train.py` will
auto-resume gradclip from its epoch-4 checkpoint via
`save_every_epoch_dir` + `resume: True`, and start weightdecay fresh
since it never got a checkpoint):

```
venv\Scripts\python.exe train.py --config configs\_scratch_exp01a_gradclip.yaml
venv\Scripts\python.exe scripts\_diag_exp01a_predictions.py --config configs\_scratch_exp01a_gradclip.yaml --checkpoint data\processed\checkpoints\_scratch_exp01a_gradclip\best.pt
venv\Scripts\python.exe train.py --config configs\_scratch_exp01a_weightdecay.yaml
venv\Scripts\python.exe scripts\_diag_exp01a_predictions.py --config configs\_scratch_exp01a_weightdecay.yaml --checkpoint data\processed\checkpoints\_scratch_exp01a_weightdecay\best.pt
```

If re-launching as one chained background call again: gate each step with
`&&` this time (not bare newlines) so a future kill of the leaf process
actually stops the chain instead of silently advancing to the next step.

**Remaining wall-clock estimate from here**: gradclip needs 1 more epoch
(~9 min) + its diagnostic (~15s); weightdecay needs all 5 epochs
(~46 min) + its diagnostic (~15s). **Roughly 55-60 minutes total**, down
from the original ~75-80 min estimate, since gradclip's 4 banked epochs
aren't lost.

**Once both are done**, the remaining Part 1 work is:
1. Read both diagnostic outputs (mean pred oil-tile vs. no-oil-tile,
   correlation with true oil fraction — the SAME real-discrimination check
   used throughout this investigation, not just raw val_dice) plus each
   run's final `val_dice`/`metrics.jsonl`.
2. Compare against natural_sample's own recorded real result (oil-IoU
   0.0799, collapsed, oil/no-oil pred means statistically indistinguishable
   — see LOG.md 2026-09-08) as the no-intervention control.
3. For a fully rigorous answer, ideally also run
   `scripts/evaluate.py --config <config> --checkpoint
   .../best.pt` (or `sweep_threshold.py`) against each new checkpoint for
   a real oil-tiles-only IoU number comparable to natural_sample's 0.0799
   — the `_diag_exp01a_predictions.py` diagnostic alone gives mean-pred/
   correlation evidence but not a full threshold-swept IoU. Judge whether
   this is worth the extra time-box given what the diagnostic alone shows
   (if either intervention clearly breaks the "flat trivial constant"
   signature, it's worth the extra confirmation; if both look identical
   to every other collapsed run, it's not).
4. State CONFIRMED/LIKELY/UNPROVEN for each intervention.
5. Give the explicit go/no-go recommendation Part 1.3 requires, and WAIT
   for confirmation before running anything beyond this (per the master
   prompt's ground rules) — do not chain into exp01a/b/c or any other new
   training automatically.
6. Deliver the FINAL REPORT combining Part 1's conclusion with the
   already-complete Part 2 findings above, plus current git state, plus
   the "what to say if a judge asks" recommendation.

## Current git state (uncommitted, as of this checkpoint)

```
 M scripts/generate_demo_assets.py
 M scripts/render_detection_overlay.py
 M src/dashboard/output/index.html
 M src/detection/train.py
 M train.py
?? configs/_scratch_exp01a_gradclip.yaml
?? configs/_scratch_exp01a_weightdecay.yaml
?? logs/_diag_collapse_intervention_gradclip_weightdecay.log
?? web/public/demo/best_iou/
```

Nothing has been committed since `2501dcb` (the two-logs commit, already
pushed). Deliberately held uncommitted until the intervention results are
in, so code + results land in one coherent commit matching this project's
own established pattern (e.g. `43f2aa9`'s "Checkpoint: ... scratch
configs/scripts... logs" style) — commit once Part 1 is fully reported,
not before.
