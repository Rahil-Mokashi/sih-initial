# A8 — Epoch-39's encoder_weights setting

**`encoder_weights='imagenet'`**, `in_channels=1`, `encoder_name='resnet18'`, `classes=1`.

## Source

`checkpoints/baseline_epoch39/MANIFEST.json`, `training_configuration.model`
field: `"smp.Unet(encoder_name='resnet18', encoder_weights='imagenet', in_channels=1, classes=1)"`.

The MANIFEST's own `_provenance_note` states this was "Reconstructed from
`src/detection/train.py`, `scripts/train_detection.py`, and LOG.md's
2026-08-25 'Real training run started' entry — NOT guessed. Fields marked
UNKNOWN could not be determined from any recorded source." This field is
not marked UNKNOWN, and is corroborated by LOG.md's own 2026-09-08
"architecture forensics" entry (Check 1): `scripts/train_detection.py`
calls `build_model()` with no arguments, and `src/detection/model.py`'s
founding commit (`e875c21`) already hardcoded
`smp.Unet(encoder_name="resnet18", encoder_weights="imagenet", in_channels=1, classes=1)`
as `build_model()`'s defaults — confirmed via direct git history trace (only
2 commits ever touched that file, neither changed this default).
