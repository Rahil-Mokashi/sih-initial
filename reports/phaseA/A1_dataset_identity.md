# A1 — Dataset identity and band order

## Dataset identity (confirmed)

Zenodo API record `https://zenodo.org/api/records/8346860` (Part I):
- Title: "Sentinel-1 SAR Oil spill image dataset for train, validate, and test deep learning models. Part I."
- Creators: Trujillo-Acatitla, Tuxpan-Vargas, Ovando-Vázquez, Monterrubio-Martínez.
- `notes` field (verbatim): "Note that only the Sentinel-1 Sigma0 images in decibels (db) with two polarizations (VV, VH) and dimensions of 2048x2048x2 are georeferenced. The masks or ground truth of each of these images are not georeferenced..."
- Related publication linked: DOI 10.1016/j.marpolbul.2024.116549 (Marine Pollution Bulletin 204, 2024).

Three-part structure matches this repo's data layout exactly:
- Part I (10.5281/zenodo.8346860) → `data/raw/zenodo_sar_oil_spill/` (Oil train/val)
- Part II (10.5281/zenodo.8253899) → `data/raw/zenodo_sar_oil_spill_part2/` (No_oil + Lookalike)
- Part III (10.5281/zenodo.13761290) → `data/raw/zenodo_sar_oil_spill_part3/` (held-out test: 150/150/150)

Manifest label counts (`data/processed/train_manifest.csv` + `val_manifest.csv`) — 1020+180=1200 oil, 582+103=685 lookalike, 582+103=685 no_oil — match the hypothesis's 1200 oil / 685+685 Part II split exactly.

## Archive-shipped documentation

`data/raw/zenodo_sar_oil_spill/README.txt` is NOT a dataset README — it is this repo's own note explaining that a 20MB truncated Zenodo download peek couldn't be extracted (7z index lives at EOF) and was deleted; it contains no band-order information. No other README/docs file ships inside any of the three extracted archive directories (`images_extracted/`, `masks_extracted/` in all three parts contain only per-class image/mask folders, no metadata files).

## Band order (VV vs VH per index) — NOT explicitly confirmed

Checked, in order:
1. Zenodo record notes field: states polarizations as "(VV, VH)" — suggestive of band-1=VV/band-2=VH by listing order, but this is a prose aside, not an explicit "band 1 is X" statement about file/array structure.
2. Marine Pollution Bulletin paper (DOI 10.1016/j.marpolbul.2024.116549): full text is paywalled (ScienceDirect/Elsevier). WebFetch on the DOI redirect returned only a "Redirecting" placeholder — no methods-section text was retrievable. A WebSearch summary independently states the paper describes "Sigma0 images... divided into 2048×2048 sub-images for both VV and VH polarizations" but does not surface explicit band-index language either.
3. A third-party GitHub repo that processes this exact dataset (`Halyjo/slicksmith-ttom`) refers to "VV and VH channels... shown separately" but does not document which index is which in its README.

**Conclusion: dataset/paper documentation is suggestive (order written as "VV, VH") but not an authoritative, explicit band-index confirmation.** This is a "value not found" — full paper text was inaccessible (paywalled), and no shipped README documents array channel order. Per the master prompt's instruction, this is deferred to the empirical result:

**A2's raw-dB contrast measurement (see `A2_band_contrast.md`) decisively identifies band index 2 as the channel carrying the real oil/water dB contrast** (median contrast −4.41 dB, 100% of 120 sampled images darker by >1dB) versus band index 1 (median contrast −0.34 dB, only 6.7% of images darker by >1dB). Whichever physical polarization band 2 actually is, it is the informative channel for oil detection — which is what matters for the Phase B go/no-go decision, independent of resolving the VV/VH label question.
