# Next iteration — real current status (from LOG.md / project_summary.md)

1. **Per-band normalization + dual-channel training** — INVESTIGATED, RULED OUT.
   LOG.md: reverting to epoch-39's own original shared [-40, 10] dB range
   "collapsed just as hard as every per-band-normalized run tried that
   night." Not the cause of the training collapse; not a live next step.

2. **Oil-aware sampling & pos_weight correction ("Experiment 02")** — TRIED, WORSE THAN BASELINE.
   No section literally named "Experiment 02" exists in LOG.md. The closest
   real trials (2026-08-27, "Reversed the whole detection-tuning
   direction"): `trial_oversample` scored 0.0828 IoU with a flat, saturated
   response; `trial_tversky` scored exactly 0.0800 at every threshold
   0.18–0.50; `trial_posweight_sched` was killed after 1 epoch at
   val_dice=0.0136, the lowest of any trial. All three underperformed the
   epoch-39 baseline.

3. **Hard-negative / lookalike-focused training ("Phase 3")** — NOT STARTED.
   No section, heading, or mention of "Phase 3" or lookalike-focused
   *training* exists anywhere in LOG.md, DECISIONS.md, or docs/ (lookalike
   *evaluation* exists and is what section 05/14 draw on; training on it
   has not been attempted).

4. **Probability calibration & reliability scoring ("Phase 5")** — NOT STARTED.
   No section named "Phase 5" exists. project_summary.md explicitly labels
   the current output a "match score," not a "confidence," because it is
   "not calibrated against labeled ground truth (a permanent,
   domain-inherent limitation)." No calibration work has been logged.
