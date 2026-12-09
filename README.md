# Accelerating Clinical Colorectal Histopathology Training Across RTX 5090 & 4× Ascend 910C

**ME2605 / DDA6204 (Fall 2026 — Training Neural Networks, Instructor: Prof. Ruoyu Sun)**  
**Author:** Ziyan Zhuang (Student ID: `260010056`)  
**Track:** AI for Science (Computational Pathology: PathMNIST-128) × Huawei Ascend 910C NPU Migration & Mechanism Study

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Hardware: RTX 5090 & 4x Ascend 910C](https://img.shields.io/badge/Hardware-RTX%205090%20%26%204x%20Ascend%20910C-0F766E.svg)](#key-results)
[![Scale: >40h NPU | 172 Seeds | 412 Branches](https://img.shields.io/badge/Scale-%3E40h%20NPU%20%7C%20172%20Seeds%20%7C%20412%20Branches-1D4ED8.svg)](#key-results)

---

## Overview

Computational pathology classifies hematoxylin-and-eosin (H&E) whole-slide tissue patches to support colorectal cancer staging (**PathMNIST-128 / NCT-CRC-HE-100K**: 107,180 `128×128` patches across 9 tissue classes: Adipose, Background, Debris, Lymphocytes, Mucus, Smooth Muscle, Normal Colon Mucosa, Cancer-Associated Stroma, and Colorectal Adenocarcinoma Epithelium).

Grounded explicitly in **ME2605 Lectures 1–7** and **TrainBridge** Ascend operator profiling, this repository contains the training pipelines, mechanism probes, verification scripts, traceable figure datasets, final English research report (`docs/ME2605_PathMNIST128_Report_20261208.pdf`), and `90 cm × 120 cm` pure-vector conference poster (`docs/ME2605_PathMNIST128_Poster_20261208.pdf`).

<p align="center">
  <img src="figures/preview/fig1_pathology_and_gpu_curves.png" alt="PathMNIST-128 H&E Tiles, RTX 5090 Loss Curves, and Clinical Recall Paradox" width="96%"/>
</p>

---

## Key Results

| Platform & Method | Course Lecture / Tool | Speedup (Clock) | Clinical Quality / Discovery |
| :--- | :--- | :--- | :--- |
| **RTX 5090 Bitwise Systems Stack** (`FP32 cache + deferred readback + libdeflate + CUDA Graph`) | Project Intro Slide 5 | **−17.8%** time-to-target (**−20.4%** early-stop) | **0.000** CE divergence; 2,527 bit-identical CUDA Graph replays |
| **RTX 5090 40% Stale-Loss Sampling** (`n = 8` seeds, 5/8 hit >2× by E8) | **Lec 6** (Update Order) & **Lec 3** (Tail Variance) | **2.85× median** (**up to 4.57×**, `476→104 s`) | **Pathology Recall Paradox:** overall test acc can rise (`+0.42 pp`) while **Smooth Muscle drops −11.99 pp** & **Lymphocytes −9.78 pp** |
| **4× Ascend 910C BF16 Migration** (`n = 4` cards, order-alternated) | **Lec 2 & 4** + TrainBridge | **1.49×** compute loop (**1.26×** paired whole-run) | **4/4 clinical guards pass** (worst ΔF1 `−0.113 pp`, worst recall `+1.368 pp`) |
| **4× Ascend 910C `mmap` + `NpuFusedAdamW`** (`2×2` factorial vs. matched BF16) | TrainBridge (`95.1%` L0 util; `>1.2k` ACL ops) | **1.334×** over BF16 (**1.83×** vs. FP32 median `165→90 s`) | **4/4 clinical guards pass**; 4.92 GB cache amortizes on Run 2 |
| **Progressive Resolution (`4+4` vs. `1+7`) & Frozen-Weight BN Probe** | **Lec 4, 5 & 7** (Kaiming-style diagnosis) | `4+4`: `1.134×` fixed vs. **`0.837×` sustained**; `1+7`: **`1.062×`** | Identical frozen ResNet-18 weights + mismatched BN stats trigger **`+0.665` CE shock** (`Macro-F1 −23.0 pp`), vanishing at E2 (`−0.0052`) |
| **Next24 Beyond-LR Study** (`23 h`, 44 cohorts, 172 seeds, 412 branches) | **Lec 5 & 6** + Grading Appendix ($eta_2$, LR ramp) | Held-out `ramp-1280`: `+3.70 s` matched vs. `1.020×` (`−83.0 s` cliff) | **E8→E24/40 sign reversals**; `n = 128` cold repeats prove **`P90 = 39.05 s`** discrete stopping cliff (`46×` wider than `0.84 s` fixed jitter); **`16.36%`** CANN `TransData` ceiling (`1.196×`) |

<p align="center">
  <img src="figures/preview/fig2_npu_acceleration_curves.png" alt="4x Ascend 910C Speedup Ladder and TrainBridge Operator Profile" width="48%"/>
  <img src="figures/preview/fig3_mechanism_bn_and_curves.png" alt="Progressive Resolution Curves and Frozen-Weight BN Shock" width="48%"/>
</p>

---

## Repository Structure

```text
me2605-pathmnist128-ascend-rtx5090/
├── docs/
│   ├── ME2605_PathMNIST128_Report_20261208.pdf     # 11-page English research report
│   └── ME2605_PathMNIST128_Poster_20261208.pdf     # 90 cm × 120 cm pure-vector conference poster
├── figures/
│   ├── fig1_pathology_and_gpu_curves.{pdf,svg}     # Authentic H&E tiles + RTX 5090 curves + recall paradox
│   ├── fig2_npu_acceleration_curves.{pdf,svg}      # 4x Ascend 910C speedup ladder + TrainBridge profile
│   ├── fig3_mechanism_bn_and_curves.{pdf,svg}      # Progressive resolution curves + frozen-weight BN shock
│   ├── fig4_horizon_cliff_and_reversals.{pdf,svg}  # Horizon reversals + 3-clock box + stopping-cliff ECDF
│   ├── *.raw-data.csv                              # Traceable figure source tables (8 CSVs)
│   ├── FIGURE_DATA_DICTIONARY.md                   # Column-level schema & receipt provenance
│   └── build_figures_v2.py                         # Publication-grade plotting script
├── results/
│   ├── CLAIMS.csv                                  # 27 receipt-verified quantitative claims
│   ├── RTX5090_MULTISEED_RESULTS.csv               # All 8 RTX 5090 seeds (including 3 E8 misses)
│   ├── BN_COUNTERFACTUAL.csv                       # Frozen-weight BatchNorm shock receipts
│   ├── LOCKED_GEOMETRY_PAIRS.csv                   # 12 frozen held-out ramp-1280 pairs
│   ├── COLD_PAIRS.csv                              # 128 cold repeat stopping-cliff pairs
│   └── DELIVERABLES_SHA256SUMS.txt                 # SHA-256 verification ledger
└── src/
    ├── baseline/                                   # Course ResNet-18 baseline (models.py, train_pathmnist_course.py)
    ├── gpu_rtx5090/                                # Bitwise systems stack, 40% stale-loss sampling & official test eval
    ├── npu_ascend910c/                             # Complete 6-stage Ascend 910C codebase (76 scripts + Ascend README)
    │   ├── README.md                               # Full Huawei Ascend 910C CANN / torch_npu / TrainBridge guide
    │   ├── 01_precision_bf16/                      # 4-card FP32 vs. BF16 replication & TrainBridge profiler export
    │   ├── 02_mmap_fused_adamw/                    # Zero-copy mmap dataset cache & NpuFusedAdamW 2x2 factorial
    │   ├── 03_progressive_resolution/              # Progressive resolution cohorts (4+4, 2+6, 1+7)
    │   ├── 04_bn_counterfactual_and_transition/    # Frozen-weight BN shock & checkpoint-fork gradient probes
    │   ├── 05_mechanisms_and_gradnorm/             # Beyond-LR tuning (Adam beta2, LR ramp, residual+q70, GradNorm)
    │   └── 06_next24_and_native_cann/              # 23h Next24 campaign, 128-pair cold cliff & native CANN probes
    └── verification/                               # Independent raw-receipt verification scripts
```

---

## Quickstart & Reproduction

### 1. Environment Setup
```bash
pip install -r requirements.txt
```
Obtain the official MedMNIST `pathmnist_128.npz` archive (verified SHA-256: `7188079f004943aa2114118010d9be2f7df758ad226a547616dd2c36d9cbdbac`) via `medmnist` or the official MedMNIST release.

### 2. RTX 5090 Baseline, Systems Stack & 40% Sampling
```bash
# Baseline ResNet-18 training
python src/baseline/train_pathmnist_course.py --data /path/to/pathmnist_128.npz

# Accelerated training & official test confusion-matrix audit
python src/gpu_rtx5090/run_efficiency.py --config src/gpu_rtx5090/effective_config_example.yaml
python src/gpu_rtx5090/quality_eval.py --help
```

### 3. Huawei Ascend 910C (Complete 6-Stage Open-Source Codebase — see [`src/npu_ascend910c/README.md`](src/npu_ascend910c/README.md))
```bash
# Stage 01: 4-card FP32 vs. BF16 order-alternated replication & TrainBridge export
python src/npu_ascend910c/01_precision_bf16/run_precision_replication.py --help
python src/npu_ascend910c/01_precision_bf16/export_profile.py --help

# Stage 02: 2x2 factorial: zero-copy mmap cache x NpuFusedAdamW
python src/npu_ascend910c/02_mmap_fused_adamw/run_rsi.py --help

# Stage 03: Progressive resolution (4+4 / 2+6 / 1+7)
python src/npu_ascend910c/03_progressive_resolution/confirm_spatial.py --help

# Stage 04: Kaiming-style frozen-weight BatchNorm counterfactual & gradient probes
python src/npu_ascend910c/04_bn_counterfactual_and_transition/state_probe.py --help
python src/npu_ascend910c/04_bn_counterfactual_and_transition/run_shadow.py --help

# Stage 05: Beyond-LR tuning (Adam beta2, LR ramp, GradNorm)
python src/npu_ascend910c/05_mechanisms_and_gradnorm/run_opt.py --help

# Stage 06: Next24 locked-geometry, 128-pair cold cliff & native CANN layout probes
python src/npu_ascend910c/06_next24_and_native_cann/run_next24.py --help
python src/npu_ascend910c/06_next24_and_native_cann/run_native.py --help
```

---

## Citation & License

Released under the [MIT License](LICENSE). If you reference this study or the PathMNIST-128 Ascend 910C operator/BatchNorm mechanism findings, please cite:

```bibtex
@misc{zhuang2026pathmnist128,
  author       = {Ziyan Zhuang},
  title        = {Accelerating Clinical Colorectal Histopathology Training Across RTX 5090 and 4x Ascend 910C: Course-Guided Optimization, BatchNorm Mechanisms, and Tissue-Recall Safety},
  year         = {2026},
  howpublished = {ME2605 / DDA6204 Course Research Project, GitHub: https://github.com/ZiyanZhuang/me2605-pathmnist128-ascend-rtx5090}
}
```
