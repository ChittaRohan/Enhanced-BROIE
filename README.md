# Enhanced BROIE: Semi-Supervised Multispectral ROI Extraction with Geospatial Localisation

**An Enhanced BROIE Framework for Semi-Supervised ROI Extraction using Multispectral Fusion and Advanced Attention with Geospatial Localization**

Final-year project (23AID498), Department of Computer Science and Engineering, Amrita Vishwa Vidyapeetham, Amritapuri.

Team 13: **Chitta Rushik Rohan**, **Gopika V**, **Nithya Anvitha Thumma**. Guide: **Dr Akshara Preethy Byju**.

---

## What this project does

The project extracts buildings, trees, cars and other land-cover objects from very-high-resolution aerial images. It returns them as **georeferenced polygons** (class, area in m², centroid latitude/longitude) while only **10–50 % of the training tiles are labelled**.

It extends the semi-supervised **BROIE** framework (Nampoothiri, Byju & Bruzzone, IGARSS 2025) with:

| Contribution | What it adds |
|---|---|
| **ORPL** (Offset-Rectified Pseudo-Labels) | Repairs pseudo-labels at object boundaries. The network predicts an offset from each boundary pixel into its own object, and the teacher's more confident interior prediction is copied back. |
| **Dual-stream multispectral generator** | Two EfficientNet-B0 encoders: RGB, plus NIR/NDVI/NDWI (or IR/NDVI/height on Vaihingen). They are fused at 5 scales by **MCF** (Multispectral Cross-Fusion). Coordinate attention and 2 deformable-attention blocks sit at the bottleneck, followed by an Enhanced SAER head that outputs class map **P**, edge map **E** and offset field **O**. 12.56 M parameters, ~6 ms per 256² tile. |
| **Semi-supervised training** | EMA mean teacher (0.999), weak/strong views with CutMix, class-adaptive thresholds τ_c ∈ [0.60, 0.85], and a PatchGAN discriminator gate. |
| **Geospatial export** | Per-tile GeoTIFFs, then mosaics, then vectorised polygons, then WGS-84 **GeoJSON / Shapefile / CSV**, then object-level F1 and centroid error. |
| **Rigorous evaluation** | Whole-orthophoto splits (no spatial leakage), a step-matched supervised baseline, 3 paired seeds (42/43/44), a paired bootstrap (2,000 resamples) and a 9-variant ablation. |

<p align="center"><img src="docs/model_overview.png" width="420" alt="Model overview"> &nbsp; <img src="docs/orpl_idea.png" width="560" alt="ORPL idea"></p>

---

## Results

All numbers are means over 3 seeds, with flip test-time augmentation. The **baseline** is the *same* network trained only on the labelled tiles. Δ is our gain with its 95 % paired-bootstrap CI.

### ISPRS Potsdam (10 cm, 6 held-out orthophotos = 726 test tiles)

| Labels | Baseline mIoU | Enhanced BROIE mIoU | Δ mIoU (95 % CI) | BF1 base → ours | Object F1 base → ours |
|---|---|---|---|---|---|
| 50 % | 71.09 ± 0.65 | **72.71 ± 0.32** | **+1.62** [+1.16, +2.11] | 69.75 → 71.86 | 58.3 → 61.3 |
| 30 % | 70.65 ± 0.35 | **72.22 ± 0.13** | **+1.57** [+1.16, +1.97] | 69.03 → 71.46 | 57.2 → 62.0 |
| 10 % | 67.98 ± 0.32 | **70.89 ± 0.29** | **+2.91** [+2.46, +3.35] | 65.48 → 69.79 | 53.7 → 59.7 |

At 10 % labels every class improves (+2.1 to +3.7 IoU points). Object centroids land about 0.5 m from the ground truth.

### ISPRS Vaihingen (9 cm, test areas 1, 3, 13 = 246 test tiles)

| Labels | Baseline mIoU | Enhanced BROIE mIoU | Δ mIoU (95 % CI) | mIoU5 (no clutter) |
|---|---|---|---|---|
| 50 % | 58.93 ± 1.10 | **59.90 ± 0.31** | **+0.98** [+0.65, +1.39] | 71.88 |
| 30 % | 59.03 ± 0.35 | **60.09 ± 0.08** | **+1.06** [+0.75, +1.49] | 72.11 |
| 10 % (62 labelled tiles) | 52.93 ± 1.28 | **59.65 ± 0.23** | **+6.73** [+6.13, +8.44] | 71.58 |

The Vaihingen test areas contain only 2 clutter pixels, so clutter IoU is 0 for every model. mIoU5 leaves clutter out. Car IoU at 10 % rises from 42.8 to 61.6.

### ORPL: with vs. without (Vaihingen, full budget, 3 seeds)

| Labels | mIoU without → with | Boundary F1 without → with |
|---|---|---|
| 50 % | 59.93 → 59.90 | 52.93 → 53.35 |
| 30 % | 60.11 → 60.09 | 55.08 → 55.42 |
| 10 % | 58.68 → **59.65 (+0.97)** | 54.78 → 55.64 |

ORPL fixes more boundary pixels than it breaks in every run, and it raises boundary F1 at every ratio. With **ground-truth (oracle) offsets**, boundary-band pseudo-label accuracy would rise from about 61 % to 71 %. The learned offsets (cosine 0.42 on Potsdam, 0.27 on Vaihingen) are the current bottleneck.

### Ablation (Potsdam, test mIoU %, 15-epoch budget, seed 42)

| Variant | 50 % | 30 % | 10 % |
|---|---|---|---|
| A0 supervised only | 71.29 | 70.27 | 67.04 |
| A2 EMA teacher + CutMix | 70.74 | 70.93 | 69.75 |
| A4 full model | 70.88 | 71.08 | 69.68 |
| A5 RGB only (no NIR stream) | 70.28 | 70.30 | 68.56 |
| A8 full model without ORPL | 70.92 | 71.06 | 70.03 |

The NIR stream is the most reliable gain (A4 − A5: +0.60 / +0.77 / +1.12). SSL helps most when labels are scarce (A4 − A0 at 10 %: +2.64). The full 9-variant tables are in `results/potsdam/*/ablation_table.csv`.

---

## Repository layout

```
Enhanced-BROIE/
├── notebooks/
│   ├── potsdam/     Enhanced_BROIE_Potsdam_SSL_{10_90,30_70,50_50}.ipynb   (local GPU, 6 GB)
│   └── vaihingen/   Enhanced_BROIE_Vaihingen_SSL_{10_90,30_70,50_50}.ipynb (Google Colab)
│                    ..._noORPL.ipynb  (same runs with ORPL switched off)
├── results/
│   ├── potsdam/<ratio>/   metrics CSV/JSON, per-seed metrics, ablation table, ORPL diagnostics,
│   │                      figures/ (31 plots), geospatial/ (WGS-84 GeoJSON + attribute CSV)
│   └── vaihingen/         summary table (3 seeds, TTA)
├── report/
│   ├── Enhanced_BROIE_Phase1_Report.pdf   submitted Phase I report
│   └── latex_draft/                        LaTeX (Overleaf) source of an earlier draft of the report
├── presentation/          final review deck (.pptx + .pdf)
├── docs/                  pipeline and architecture diagrams
└── requirements.txt
```

Notebook outputs are stripped to keep the repo small. Each notebook is self-contained and runs top to bottom in this order:

1. Data discovery, preprocessing and the whole-image split
2. Statistics and eight unit tests
3. Baseline + SSL for 3 seeds
4. Aggregation and bootstrap
5. Ablations and ORPL diagnostics
6. Geospatial export

## Data (not included)

The ISPRS 2D Semantic Labeling **Potsdam** and **Vaihingen** datasets are **not redistributed** here. Request them from ISPRS / DGPF (ISPRS 2D Semantic Labeling Contest) and follow their terms of use.

- **Potsdam:** point `BROIE_DATA_ROOT` (or `CFG["DATA_ROOT"]` in Cell 01) to a folder containing `4_Ortho_RGBIR/` (with `.tfw` files) and `5_Labels_all/`.
- **Vaihingen:** the Colab notebooks expect the ISPRS Vaihingen folders in Google Drive. See Cell 01 for paths.

Trained weights (`.pth`) are not included because of their size.

## Running

```bash
pip install -r requirements.txt
# then open a notebook, set the data path in Cell 01 and run all cells
```

Defaults:
- Potsdam: RTX 4050 Laptop (6 GB), AMP, batch 6 labelled + 6 unlabelled, AdamW 6e-4 with OneCycle, up to 50 SSL epochs × 300 steps with early stopping on validation mIoU.
- Vaihingen: Colab T4.

## Limitations

- Potsdam was downsampled to 10 cm and EfficientNet-B0 was used, to fit a 6 GB GPU.
- The discriminator gate collapses (the gate stays around 0.97–0.99) and adds little.
- ORPL's test-time gain is limited by offset accuracy.
- The ablations use a single seed and a 15-epoch budget.
- Our whole-image split protocol differs from published SSL benchmarks, so absolute numbers are not directly comparable.
- Vaihingen has no real georeference, so its polygon positions are approximate.

## References

- S. S. Nampoothiri, A. P. Byju, L. Bruzzone, "A novel boundary aware semi-supervised adversarial learning framework for region-of-interest extraction," *IEEE IGARSS*, 2025.
- F. Rottensteiner et al., "The ISPRS benchmark on urban object classification and 3D building reconstruction," *ISPRS Annals*, I-3, 2012.

## Acknowledgements

We thank our guide Dr Akshara Preethy Byju, and ISPRS / DGPF for the Potsdam and Vaihingen benchmark data.
