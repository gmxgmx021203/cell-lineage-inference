# Distinguishing Cell Division from Mask Splits through Daughter Motion and Lineage Inference

Reference implementation of *Distinguishing Cell Division from Mask Splits through Daughter Motion and Lineage Inference*.

This repository implements two-stage label-free cell lineage reconstruction on frozen segmentation masks, a mask-only Stage 2 adapter for external trackers, and the nine-checkpoint three-generation family (`Fam9`) and `CHOTA` evaluators.

---

## 1. Overview and Paper-to-Code Mapping

| Paper Section & Equations | Module & Entry Points |
|---|---|
| **Sec. 2** — 6D state extraction ($s_{xy} = \max(6, 1.25 r_0)$ and 4-layer volume-preserving RealNVP) | `lineage_inference/stage1.py`: `extract_video_observations`, `VolumePreservingCoordMap` |
| **Sec. 2.1, Eqs. (1)–(2)** — Continuous-time interphase SDE, orthonormal $(\mathbf{c}, \mathbf{r})$ daughter recoil, $Q=4$ Gauss–Legendre quadrature, unlabeled EM, and candidate forest $\mathcal{T}$ | `lineage_inference/stage1.py`: `AsynchronousMultiHorizonLineageModel`, `fit_and_build_stage1_forest` |
| **Sec. 2.2, Eq. (3)** — Competing non-mitotic window log-gains for shared-mask contact $\mathcal{C}(d,l)$, unlinked entry $\mathcal{U}(l)$, transient fragment $\mathcal{F}(l)$, and post-contact dropout $\hat{p}_{\mathrm{miss}\mid\mathrm{coal}}$ | `lineage_inference/stage2.py`: `Stage1WindowAdapter`, `estimate_post_coalescence_miss`, `score_competing_actions` |
| **Sec. 2.3, Eqs. (4)–(5)** — Age-maturation penalty $R(\tilde{t}_u - \beta)$ and HiGHS binary MILP with fragment-donor mutual exclusion $f_d + \sum_{(u,a):\,\mathrm{donor}(a)=d} y_{u,a} \le 1$ | `lineage_inference/stage2.py`: `CandidateForest.mature`, `solve_lineage_milp` |
| **Sec. 2.3 / Sec. 3.4** — Closed-form mask-only adapter for external trackers | `lineage_inference/stage2.py`: `build_pure_mask_movie`, `ClosedFormMaskAdapter`, `run_external_tracker_revision` |
| **Sec. 3.1** — Three-generation family F1 (`Fam9`), `CHOTA`, and `<1.5 h` cycle diagnostics | `lineage_inference/metrics.py`: `evaluate_lineage_against_ctc_gt`, `compute_chota` |

Stage 1 uses four quadrature nodes, strides `{1, 2, 4}`, and fitting seeds `101, 102, 103`. Stage 2 uses a four-frame horizon (`W = 4`) and solves the candidate-forest MILP to zero relative optimality gap. The mask-only external adapter runs Stage 2 directly on exported masks and tracks.

---

## 2. Environment Setup

Requires **Python >= 3.10**:

```bash
pip install -r requirements.txt
# Optional editable install:
pip install -e .
```

Run the self-contained smoke test suite from the repository root (includes synthetic tracking and evaluation sequences):

```bash
python tests/test_smoke_pipeline.py
```

---

## 3. Data Preparation (Cell Tracking Challenge Format)

Download public 2D sequences from the [Cell Tracking Challenge](https://celltrackingchallenge.net/) (`Fluo-N2DL-HeLa`, `PhC-C2DL-PSC`, `DIC-C2DH-HeLa`, `PhC-C2DH-U373`, `Fluo-C2DL-MSC`) and generate per-frame instance masks (`mask000.tif ...` or `mask0000.tif ...`):

- **Auto**: `Cellpose 3` (`cyto3`) using its size model (`size_cyto3.npy`) on up to five sampled frames (`np.unique(np.linspace(T // 5, T - 1, min(5, T), dtype=int))`), applying the median estimated diameter across the sequence.
- **CP3**: `Cellpose 3` (`cyto3`) at a sequence-level diameter estimated upstream from unlabeled images prior to segmentation. (Note that this upstream segmentation diameter is distinct from twice the post-segmentation median equivalent mask radius $r_0$ used for coordinate normalization in Stage 1.)
- **SAM**: `Cellpose-SAM` (`cpsam_v2`) with default diameter settings. All Cellpose runs use grayscale input and batch size 16 (`channels=[0, 0]` for `cyto3`).

Diameters (in pixels, rounded to three decimals; `Auto` applied the unrounded median) used to generate the shared mask sets:

| Video | Auto | CP3 |
|---|---:|---:|
| Fluo-N2DL-HeLa 01 | 24.644 | 22.454 |
| Fluo-N2DL-HeLa 02 | 25.731 | 25.802 |
| PhC-C2DL-PSC 01 | 16.352 | 13.872 |
| PhC-C2DL-PSC 02 | 16.391 | 13.790 |
| DIC-C2DH-HeLa 01 | 82.826 | 114.212 |
| DIC-C2DH-HeLa 02 | 23.602 | 116.000 |
| PhC-C2DH-U373 01 | 53.643 | 62.805 |
| PhC-C2DH-U373 02 | 31.875 | 49.641 |
| Fluo-C2DL-MSC 01 | 46.661 | 65.446 |
| Fluo-C2DL-MSC 02 | 40.965 | 116.000 |

Expected directory layout per sequence (e.g., `01`):

```text
<dataset_root>/
├── 01/                  # Raw microscopy frames: t000.tif, t001.tif, ...
├── 01_GT/TRA/           # Reference tracking annotations: man_track.txt, man_track000.tif, ...
└── 01_MASKS_CP3/        # Frozen per-frame instance masks: mask000.tif, mask001.tif, ...
```

---

## 4. Running Inference, Ablations, and Evaluation

### 4.1 Full Two-Stage Pipeline (Table 1)
Run separately per sequence and seed (`101`, `102`, `103`). Stage 1 uses a GPU when available (set `CUDA_VISIBLE_DEVICES=""` for CPU-only execution); Stage 2 runs on CPU:

```bash
python scripts/run_full_pipeline.py \
  --images <dataset_root>/01 \
  --masks  <dataset_root>/01_MASKS_CP3 \
  --out    <output_root>/01_RES_seed101 \
  --seed   101
```

### 4.2 Equal-Budget Controls and Mechanism Ablations (Table 2)
Run on the same images, masks, and seed. `--independent-motion` keeps the fitted Stage 1 weights and switches both candidate-forest decoding and Stage 2 division scoring to the moment-matched independent daughter law:

```bash
# 2x2 decoding arms:
python scripts/run_full_pipeline.py --images <...>/01 --masks <...>/01_MASKS_CP3 --out <...>/indep_only   --independent-motion --stage1-only
python scripts/run_full_pipeline.py --images <...>/01 --masks <...>/01_MASKS_CP3 --out <...>/coupled_only --stage1-only
python scripts/run_full_pipeline.py --images <...>/01 --masks <...>/01_MASKS_CP3 --out <...>/indep_joint  --independent-motion

# Equal-budget revocation controls:
python scripts/run_full_pipeline.py --images <...>/01 --masks <...>/01_MASKS_CP3 --out <...>/eq_shortest  --equal-budget shortest_cycle
python scripts/run_full_pipeline.py --images <...>/01 --masks <...>/01_MASKS_CP3 --out <...>/eq_single_id --equal-budget single_id_milp

# Stage 2 single-factor ablations:
python scripts/run_full_pipeline.py --images <...>/01 --masks <...>/01_MASKS_CP3 --out <...>/wo_contact   --no-contact
python scripts/run_full_pipeline.py --images <...>/01 --masks <...>/01_MASKS_CP3 --out <...>/wo_maturity  --no-maturity
python scripts/run_full_pipeline.py --images <...>/01 --masks <...>/01_MASKS_CP3 --out <...>/wo_fragment  --no-fragment
python scripts/run_full_pipeline.py --images <...>/01 --masks <...>/01_MASKS_CP3 --out <...>/wo_vis       --no-post-contact-vis
```

### 4.3 Plug-In Revision on External Trackers (Table 3)
Given an external tracker's CTC `RES` folder (`mask*.tif` + `res_track.txt`, e.g., from `LapTrack` or `Trackastra`), run mask-only Stage 2 revision:

```bash
python scripts/run_external_adapter.py \
  --input-res <external_tracker_01_RES> \
  --out       <external_tracker_01_RES_plus_ours>
```

### 4.4 Lineage Evaluation (`Fam9`, `CHOTA`, Short Cycles, Official CTC)
Evaluate per-sequence `Fam9`, `CHOTA`, division counts, and `<1.5 h` cycles:

```bash
python scripts/evaluate_lineage.py \
  --gt-tra  <dataset_root>/01_GT/TRA \
  --res     <output_root>/01_RES_seed101 \
  --dataset PhC-C2DL-PSC
```

To aggregate across sequences `01` and `02` as in Tables 1–3: for each seed, sum `matched_families`, `pred_families`, and `gt_families` over both sequences, compute `Fam9 = 200 * matched / (pred + gt)`, and report the mean and population standard deviation across seeds `101, 102, 103` (for deterministic external trackers, pool both sequences once). `CHOTA` is averaged across sequences and then across seeds; short-cycle and false-division counts are summed over the evaluated runs.

Official `SEG`, `DET`, and `TRA` scores are computed with the Cell Tracking Challenge C++ binaries (`SEGMeasure`, `DETMeasure`, `TRAMeasure`), and `BC(1)` / `CCA` with `py-ctcmetrics`.
