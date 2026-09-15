"""
Scratch diagnostic (not part of the pipeline): read-only survey of
max(|weight|) across EVERY checkpoint that already exists on disk,
grouped by run, to check whether tonight's pos_weight=1 full-scale run's
unbounded weight growth (684 -> 179,365 over 10 epochs, see LOG.md
2026-09-09 architecture-forensics entry) is unique to that run, or a
general property of this training setup -- specifically: does the
epoch-39 checkpoint (the one that achieved real oil-IoU=0.1074) show
bounded weight growth, in contrast?

Loads each checkpoint's model_state_dict only (map_location="cpu"), never
constructs a model or touches any data -- no inference, no training.
"""
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
CKPT_ROOT = REPO_ROOT / "data" / "processed" / "checkpoints"


def max_abs_weight(state_dict) -> tuple[float, bool]:
    max_abs = 0.0
    all_finite = True
    for tensor in state_dict.values():
        if not torch.is_floating_point(tensor):
            continue
        if not torch.isfinite(tensor).all():
            all_finite = False
            continue
        m = tensor.abs().max().item()
        if m > max_abs:
            max_abs = m
    return max_abs, all_finite


def describe(path: Path) -> str:
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:
        return f"  {path.name}: FAILED TO LOAD ({e})"
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
        epoch = ckpt.get("epoch", "?")
        val_loss = ckpt.get("val_loss", "?")
        val_dice = ckpt.get("val_dice", "?")
    else:
        # a handful of very old checkpoints (e.g. sanity_unet_resnet18.pt) may be a bare state_dict
        state_dict = ckpt
        epoch, val_loss, val_dice = "?", "?", "?"
    max_abs, finite = max_abs_weight(state_dict)
    return f"  {path.name}: epoch={epoch}  max_abs_weight={max_abs:.4f}  finite={finite}  val_loss={val_loss}  val_dice={val_dice}"


def main() -> None:
    print("=== epoch-39 baseline (the checkpoint that achieved real oil-IoU=0.1074) ===")
    for p in [
        REPO_ROOT / "checkpoints" / "baseline_epoch39" / "unet_resnet18_epoch39.pt",
        CKPT_ROOT / "latest_unet_resnet18_epoch39_backup.pt",
    ]:
        if p.exists():
            print(describe(p))
        else:
            print(f"  {p}: MISSING")

    print("\n=== later points on the SAME original run (post-epoch-39 continuation, if present) ===")
    for p in [CKPT_ROOT / "_epoch45_check_best.pt", CKPT_ROOT / "latest_unet_resnet18.pt",
              CKPT_ROOT / "best_unet_resnet18.pt", CKPT_ROOT / "final_unet_resnet18.pt"]:
        if p.exists():
            print(describe(p))
        else:
            print(f"  {p}: MISSING")

    print("\n=== exp01a_band1_perband (pos_weight=32.6, tonight's real ablation arm, 15 epochs, keep_last_n=3) ===")
    epochs_dir = CKPT_ROOT / "exp01a_band1_perband" / "epochs"
    for p in sorted(epochs_dir.glob("epoch_*.pt")):
        print(describe(p))

    print("\n=== exp01b_band2_perband (pos_weight=32.6, band 2) ===")
    d = CKPT_ROOT / "exp01b_band2_perband"
    for p in sorted(d.glob("*.pt")):
        print(describe(p))
    epochs_dir = d / "epochs"
    if epochs_dir.exists():
        for p in sorted(epochs_dir.glob("epoch_*.pt")):
            print(describe(p))

    print("\n=== other completed/partial runs tonight (all pos_weight=32.6 unless noted) ===")
    scratch_runs = [
        "_scratch_exp01a_biasinit", "_scratch_exp01a_curriculum_phase1", "_scratch_exp01a_curriculum_phase2",
        "_scratch_exp01a_focal", "_scratch_exp01a_fullmanifest", "_scratch_exp01a_lr_reduced",
        "_scratch_exp01a_natural_sample", "_scratch_exp01a_old_norm", "_scratch_exp01a_posweight3",
        "_scratch_exp01a_tversky", "_scratch_exp01a_posweight1_fullscale",  # pos_weight=1, included for direct comparison
    ]
    for run in scratch_runs:
        d = CKPT_ROOT / run
        epochs_dir = d / "epochs"
        print(f"\n  -- {run} --")
        if epochs_dir.exists():
            for p in sorted(epochs_dir.glob("epoch_*.pt")):
                print(describe(p))
        else:
            print(f"    no epochs/ dir")

    print("\n=== older trial runs (trial_oversample / trial_posweight_sched / trial_tversky -- pre-tonight) ===")
    for run in ("trial_oversample", "trial_posweight_sched", "trial_tversky"):
        d = CKPT_ROOT / run
        print(f"\n  -- {run} --")
        for p in sorted(d.glob("*.pt")):
            print(describe(p))


if __name__ == "__main__":
    main()
