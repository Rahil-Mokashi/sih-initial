"""
Training loop for the oil-spill segmentation model.

Uses torch.cuda.amp mixed precision from the start (VRAM is the binding
constraint on the 6GB RTX 4050 -- see DECISIONS.md), with optional gradient
accumulation to simulate a larger effective batch size on small physical
batches. Tracks loss, wall-clock time, and peak VRAM per epoch so future
sessions know exactly how much headroom exists before scaling up further.

Extended (real training run, see DECISIONS.md "Train/val/test
methodology") with an optional validation pass: after each epoch, if
`val_dataset` is given, evaluates val loss + Dice score (no grad, eval
mode) and saves a *separate* "best" checkpoint whenever val Dice improves
-- distinct from the final-epoch checkpoint, since the last epoch isn't
necessarily the best one.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.utils.data import DataLoader

from detection.losses import dice_loss


def _unpack_batch(batch, device: torch.device, channels_last: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Handles both the plain (images, masks) batches every dataset produced
    before nodata masking existed, and the (images, masks, valid) batches
    ZenodoTileDataset(return_nodata_mask=True) now produces -- so this loop
    doesn't need to know or care which dataset it's iterating.

    channels_last (default False, no change to any existing caller): moves
    `images` to `device` in torch.channels_last memory format instead of
    the default contiguous layout. Only `images` -- the tensor that
    actually flows through the model's conv layers -- not masks/valid,
    which channels_last has no meaningful effect on."""
    if len(batch) == 3:
        images, masks, valid = batch
        images = images.to(device, memory_format=torch.channels_last) if channels_last else images.to(device)
        return images, masks.to(device), valid.to(device)
    images, masks = batch
    images = images.to(device, memory_format=torch.channels_last) if channels_last else images.to(device)
    return images, masks.to(device), None


def capture_rng_state(dataset, device: torch.device) -> dict:
    """Python/NumPy/Torch RNG state, plus a dataset's own augmentation RNG
    if it exposes one (ZenodoTileDataset.rng is a np.random.Generator) --
    needed for TRUE resume (Phase 1.7): restoring model/optimizer state
    alone still leaves training on a different random trajectory (batch
    shuffling, augmentation draws) than an uninterrupted run would have
    taken."""
    state = {
        "python_random": random.getstate(),
        "numpy_random": np.random.get_state(),
        "torch_random": torch.get_rng_state(),
    }
    if device.type == "cuda":
        state["torch_cuda_random"] = torch.cuda.get_rng_state_all()
    dataset_rng = getattr(dataset, "rng", None)
    if dataset_rng is not None and hasattr(dataset_rng, "bit_generator"):
        state["dataset_rng_state"] = dataset_rng.bit_generator.state
    return state


def restore_rng_state(state: dict | None, dataset, device: torch.device) -> None:
    if not state:
        return
    random.setstate(state["python_random"])
    np.random.set_state(state["numpy_random"])
    torch.set_rng_state(state["torch_random"].cpu())  # torch.set_rng_state requires a CPU ByteTensor;
    # torch.load(..., map_location=device) may have moved this to GPU if device is cuda
    if device.type == "cuda" and "torch_cuda_random" in state:
        torch.cuda.set_rng_state_all([t.cpu() for t in state["torch_cuda_random"]])  # same CPU-tensor requirement as torch.set_rng_state
    dataset_rng = getattr(dataset, "rng", None)
    if dataset_rng is not None and "dataset_rng_state" in state:
        dataset_rng.bit_generator.state = state["dataset_rng_state"]


@dataclass
class EpochStats:
    epoch: int
    loss: float
    seconds: float
    peak_vram_mb: float | None
    val_loss: float | None = None
    val_dice: float | None = None


@dataclass
class TrainResult:
    history: list[EpochStats] = field(default_factory=list)
    best_val_dice: float | None = None
    best_epoch: int | None = None


def _resolve_amp(amp: bool | None, device: torch.device) -> bool:
    """amp=None (default) reproduces the exact original hardcoded behavior
    (AMP whenever the device is cuda). An explicit True/False is honored,
    but only on cuda -- AMP has no meaningful effect on CPU, and the
    autocast/GradScaler calls below are always parameterized for the
    "cuda" device_type, so forcing amp=True on a CPU run would be
    incoherent rather than merely a no-op."""
    if amp is None:
        return device.type == "cuda"
    return bool(amp) and device.type == "cuda"


@torch.no_grad()
def evaluate(model: torch.nn.Module, dataset, loss_fn: torch.nn.Module, device: torch.device, batch_size: int = 8,
             num_workers: int = 0, amp: bool | None = None, channels_last: bool = False) -> tuple[float, float]:
    """Returns (avg_loss, avg_dice_score) over the dataset. Dice score = 1 - dice_loss, so higher is better.

    amp: None (default) = old hardcoded "on iff cuda" behavior; True/False
    explicitly turns AMP on/off (still gated to cuda -- see _resolve_amp).
    channels_last: converts the model and each image batch to
    torch.channels_last memory format (a real layout change some conv
    workloads run faster in on modern GPUs) -- default False, no effect on
    any existing caller.

    persistent_workers is always False here (unlike the train loader): this
    loader is rebuilt from scratch every epoch and iterated exactly once, so
    there is nothing for persistence to keep alive -- workers are spawned,
    used for one pass, and torn down before returning, same as train's
    persistent workers are still alive."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                         persistent_workers=False)
    total_loss, total_dice, n_batches = 0.0, 0.0, 0
    use_amp = _resolve_amp(amp, device)

    for batch in loader:
        images, masks, valid = _unpack_batch(batch, device, channels_last=channels_last)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
            loss = loss_fn(logits, masks, mask=valid)
            dice_score = 1 - dice_loss(logits, masks, mask=valid)
        total_loss += loss.item()
        total_dice += dice_score.item()
        n_batches += 1

    model.train()
    return total_loss / max(n_batches, 1), total_dice / max(n_batches, 1)


def train(
    model: torch.nn.Module,
    dataset,
    loss_fn: torch.nn.Module,
    device: torch.device,
    epochs: int = 5,
    batch_size: int = 2,
    grad_accum_steps: int = 1,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    checkpoint_path: str | Path | None = None,
    val_dataset=None,
    best_checkpoint_path: str | Path | None = None,
    num_workers: int = 0,
    latest_checkpoint_path: str | Path | None = None,
    resume: bool = True,
    use_lr_scheduler: bool = False,
    lr_monitor: str = "val_loss",
    lr_patience: int = 3,
    lr_factor: float = 0.5,
    lr_min: float = 1e-6,
    sampler=None,
    save_every_epoch_dir: str | Path | None = None,
    keep_last_n: int = 3,
    metrics_jsonl_path: str | Path | None = None,
    save_rng_state: bool = False,
    amp: bool | None = None,
    channels_last: bool = False,
    on_epoch_end: Callable[[EpochStats], None] | None = None,
    eval_num_workers: int = 2,
    grad_clip_norm: float | None = None,
) -> TrainResult:
    """
    on_epoch_end, if given, is called with that epoch's EpochStats right
    after it's appended to result.history (after the epoch's own print
    line, before checkpoint/metrics-file writes) -- purely an
    observability hook, e.g. for a caller that wants to print a one-time
    "here's the measured rate" message without needing to change this
    loop's own checkpointing/logging. Defaults to None: zero behavior
    change for every existing caller. Exceptions inside it are NOT caught
    -- a broken hook should fail loudly, not silently swallow a real error.

    amp: None (default) reproduces the exact original hardcoded "AMP iff
    cuda" behavior for every existing caller. Pass True/False to make it an
    explicit, config-driven choice instead (see _resolve_amp) -- still only
    takes effect on cuda.

    channels_last: False (default, no change to any existing caller) keeps
    the model/inputs in the standard contiguous memory layout. True moves
    the model to torch.channels_last (a NHWC-equivalent layout some conv
    workloads run measurably faster in on modern GPU tensor cores) and
    converts each image batch to match -- masks/valid targets are left
    alone, channels_last has no meaningful effect on them.

    latest_checkpoint_path, if given, is overwritten after every epoch
    (model + optimizer + scaler state, epoch number, best-so-far
    tracking, full history) -- a resume point distinct from
    best_checkpoint_path (only written when val_dice improves) and
    checkpoint_path (only written once, at the very end). If `resume` is
    true and that file already exists when train() is called, training
    picks up from the epoch after the saved one instead of starting over
    -- added so a long run (multi-GB VRAM, hours per epoch) surviving a
    laptop sleep/hibernate/crash costs at most one epoch, not everything
    already done. See LOG.md for why this was added.

    use_lr_scheduler opts into a ReduceLROnPlateau (only when val_dataset
    is given), monitoring `lr_monitor` ("val_loss", mode=min, or
    "val_dice", mode=max). Off by default and deliberately separate from
    loss-function choice: after the real 60-epoch run plateaued *below*
    the trivial "predict all oil" Dice baseline (see LOG.md), the
    diagnosed primary cause was pos_weight fighting Dice, not missing LR
    decay -- so a loss-function trial should run with this off to isolate
    that variable, while a pos_weight trial can turn it on. Scheduler
    state is saved to latest_checkpoint_path and restored on resume.

    sampler, if given (e.g. a WeightedRandomSampler from
    detection.dataset.compute_oil_tile_weights), replaces `shuffle=True`
    -- PyTorch's DataLoader disallows both at once. Added as a separate,
    independently-testable lever from loss/pos_weight: most training
    tiles have zero oil pixels (no_oil/lookalike images are 100% zero by
    construction), which pos_weight cannot address since it only
    reweights pixels within a tile that already has some oil.

    grad_clip_norm (default None, no behavior change for every existing
    caller): if given, clips the gradient L2 norm to this value via
    torch.nn.utils.clip_grad_norm_ right before the optimizer step, unscaling
    the AMP GradScaler first so the clip threshold is in real gradient units
    rather than scaled fp16 units. Added for the Sep-2026 collapse-
    investigation's grad-clipping intervention test (see LOG.md) -- every
    run through epoch-39 and every collapsed run since had NO clipping at
    all, so this is a genuinely new condition, not a reproduction of
    anything already tried.

    eval_num_workers (default 2, independent of `num_workers` which is the
    train loader's setting): workers for evaluate()'s own DataLoader, which
    runs once per epoch while the train loader's `num_workers` persistent
    workers are still alive in the background. A small, separate worker
    count keeps eval from being fully serial (num_workers=0, safe but slow
    -- see LOG.md's 2026-09-08 curriculum entry, where eval alone grew to
    ~35-45 min/epoch this way) without recreating the concurrent-process
    spike (train's persistent workers + eval's own, forwarded 1:1) that
    caused the 2026-09-07 paging-file-exhaustion crash. eval's loader also
    always uses persistent_workers=False (see evaluate()'s docstring) since
    it's rebuilt fresh every epoch and iterated exactly once.

    save_every_epoch_dir/keep_last_n/metrics_jsonl_path/save_rng_state
    (Phase 1.6/1.7, all default off so scripts/train_detection.py's exact
    prior behavior is unchanged): save_every_epoch_dir writes a full
    resumable checkpoint every epoch to `{dir}/epoch_NNNN.pt`, pruning to
    the last `keep_last_n` (so a disconnected Colab session loses at most
    one epoch of Drive-quota'd history, not everything). If given and
    `latest_checkpoint_path` is None, resume picks up from the newest file
    in that directory instead. metrics_jsonl_path appends one flushed JSON
    line per epoch, so a killed session still leaves a readable history
    even if no checkpoint save completed. save_rng_state additionally
    captures/restores Python/NumPy/Torch RNG state (see capture_rng_state/
    restore_rng_state) so a true resume continues on the same random
    trajectory an uninterrupted run would have taken, not just from the
    same model weights.
    """
    if channels_last:
        model.to(device, memory_format=torch.channels_last)
    else:
        model.to(device)
    model.train()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=(sampler is None), sampler=sampler, num_workers=num_workers,
                         persistent_workers=(num_workers > 0))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    use_amp = _resolve_amp(amp, device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    scheduler = None
    if use_lr_scheduler and val_dataset is not None:
        mode = "max" if lr_monitor == "val_dice" else "min"
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode=mode, factor=lr_factor, patience=lr_patience, min_lr=lr_min
        )

    result = TrainResult()
    start_epoch = 1

    if resume and latest_checkpoint_path is not None and Path(latest_checkpoint_path).exists():
        ckpt = torch.load(latest_checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if use_amp and ckpt.get("scaler_state_dict"):
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        if scheduler is not None and ckpt.get("scheduler_state_dict"):
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        result.best_val_dice = ckpt.get("best_val_dice")
        result.best_epoch = ckpt.get("best_epoch")
        result.history = [EpochStats(**h) for h in ckpt.get("history", [])]
        print(f"Resumed from {latest_checkpoint_path}: continuing at epoch {start_epoch}/{epochs} "
              f"(best_val_dice={result.best_val_dice} at epoch {result.best_epoch})")
        if save_rng_state:
            restore_rng_state(ckpt.get("rng_state"), dataset, device)

    if resume and latest_checkpoint_path is None and save_every_epoch_dir is not None:
        epoch_ckpts = sorted(Path(save_every_epoch_dir).glob("epoch_*.pt")) if Path(save_every_epoch_dir).exists() else []
        if epoch_ckpts:
            latest_epoch_ckpt = epoch_ckpts[-1]
            ckpt = torch.load(latest_epoch_ckpt, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if use_amp and ckpt.get("scaler_state_dict"):
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            if scheduler is not None and ckpt.get("scheduler_state_dict"):
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            start_epoch = ckpt["epoch"] + 1
            result.best_val_dice = ckpt.get("best_val_dice")
            result.best_epoch = ckpt.get("best_epoch")
            result.history = [EpochStats(**h) for h in ckpt.get("history", [])]
            if save_rng_state:
                restore_rng_state(ckpt.get("rng_state"), dataset, device)
            print(f"Resumed from {latest_epoch_ckpt}: continuing at epoch {start_epoch}/{epochs} "
                  f"(best_val_dice={result.best_val_dice} at epoch {result.best_epoch})")

    for epoch in range(start_epoch, epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()

        epoch_loss = 0.0
        n_batches = 0
        optimizer.zero_grad()

        for step, batch in enumerate(loader):
            images, masks, valid = _unpack_batch(batch, device, channels_last=channels_last)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = loss_fn(logits, masks, mask=valid) / grad_accum_steps

            scaler.scale(loss).backward()

            if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(loader):
                if grad_clip_norm is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            epoch_loss += loss.item() * grad_accum_steps
            n_batches += 1

        elapsed = time.perf_counter() - start
        avg_loss = epoch_loss / max(n_batches, 1)
        peak_vram_mb = (
            torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else None
        )

        val_loss, val_dice = (None, None)
        if val_dataset is not None:
            # eval_num_workers, NOT the train loader's num_workers: forwarding
            # the train num_workers here meant every epoch spawned that many
            # fresh eval workers on top of the already-alive persistent train
            # workers, peaking at 2x num_workers concurrent processes right at
            # eval time -- the actual mechanism behind the 2026-09-07
            # paging-file-exhaustion crash (train.py --config
            # _scratch_exp01a_natural_sample.yaml). A separate, smaller
            # eval_num_workers (default 2) still parallelizes eval -- avoiding
            # the fully-serial num_workers=0 fallback that grew eval to
            # ~35-45 min/epoch on the full validation set -- without adding
            # back that many concurrent processes.
            val_loss, val_dice = evaluate(model, val_dataset, loss_fn, device, batch_size=batch_size,
                                           num_workers=eval_num_workers, amp=amp, channels_last=channels_last)
            if scheduler is not None:
                lr_before = optimizer.param_groups[0]["lr"]
                scheduler.step(val_dice if lr_monitor == "val_dice" else val_loss)
                lr_after = optimizer.param_groups[0]["lr"]
                if lr_after < lr_before:
                    print(f"  {lr_monitor} plateaued -> lr {lr_before:.2e} -> {lr_after:.2e}")

        stats = EpochStats(epoch=epoch, loss=avg_loss, seconds=elapsed, peak_vram_mb=peak_vram_mb,
                            val_loss=val_loss, val_dice=val_dice)
        result.history.append(stats)
        vram_str = f"{peak_vram_mb:.0f}MB" if peak_vram_mb is not None else "n/a"
        val_str = f"  val_loss={val_loss:.4f}  val_dice={val_dice:.4f}" if val_dataset is not None else ""
        lr_str = f"  lr={optimizer.param_groups[0]['lr']:.2e}"
        print(f"epoch {epoch}/{epochs}  loss={avg_loss:.4f}  time={elapsed:.1f}s  peak_vram={vram_str}{val_str}{lr_str}")

        if on_epoch_end is not None:
            on_epoch_end(stats)

        if metrics_jsonl_path is not None:
            metrics_jsonl_path = Path(metrics_jsonl_path)
            metrics_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with open(metrics_jsonl_path, "a") as f:
                f.write(json.dumps(asdict(stats)) + "\n")
                f.flush()

        if val_dataset is not None and (result.best_val_dice is None or val_dice > result.best_val_dice):
            result.best_val_dice = val_dice
            result.best_epoch = epoch
            if best_checkpoint_path is not None:
                best_checkpoint_path = Path(best_checkpoint_path)
                best_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "val_dice": val_dice,
                }, best_checkpoint_path)
                print(f"  new best val_dice={val_dice:.4f} at epoch {epoch} -> saved to {best_checkpoint_path}")

        if latest_checkpoint_path is not None:
            latest_checkpoint_path = Path(latest_checkpoint_path)
            latest_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict() if use_amp else None,
                "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                "epoch": epoch,
                "best_val_dice": result.best_val_dice,
                "best_epoch": result.best_epoch,
                "history": [asdict(h) for h in result.history],
            }, latest_checkpoint_path)

        if save_every_epoch_dir is not None:
            save_every_epoch_dir = Path(save_every_epoch_dir)
            save_every_epoch_dir.mkdir(parents=True, exist_ok=True)
            epoch_ckpt = {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict() if use_amp else None,
                "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                "epoch": epoch,
                "best_val_dice": result.best_val_dice,
                "best_epoch": result.best_epoch,
                "history": [asdict(h) for h in result.history],
            }
            if save_rng_state:
                epoch_ckpt["rng_state"] = capture_rng_state(dataset, device)
            torch.save(epoch_ckpt, save_every_epoch_dir / f"epoch_{epoch:04d}.pt")

            existing = sorted(save_every_epoch_dir.glob("epoch_*.pt"))
            for old in existing[:-keep_last_n] if keep_last_n > 0 else []:
                old.unlink()

    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "final_loss": result.history[-1].loss if result.history else None,
        }, checkpoint_path)
        print(f"saved final-epoch checkpoint to {checkpoint_path}")

    return result


def load_checkpoint(model: torch.nn.Module, checkpoint_path: str | Path, device: torch.device) -> torch.nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model
