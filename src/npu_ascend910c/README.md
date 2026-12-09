# Huawei Ascend 910C NPU Open-Source Codebase (6 Complete Stages)

This directory contains the complete, self-contained **Huawei Ascend 910C (`torch_npu` / CANN)** training, profiling, counterfactual mechanism probe, and multi-horizon audit codebase (>40 hours total compute across 4× Ascend 910C cards, 44 cohorts, 172 seeds, 412 branches).

## Ascend 910C Runtime Prerequisites

- **Hardware:** 1–4× Huawei Ascend 910C NPU (64 GB HBM per die)
- **Software:** CANN toolkit + matching `torch` & `torch_npu` + `timm`, `numpy`, `scipy`, `scikit-learn`
- **Dataset:** Official MedMNIST `pathmnist_128.npz` (SHA-256: `7188079f004943aa2114118010d9be2f7df758ad226a547616dd2c36d9cbdbac`)
- **TrainBridge Profiling:** Full L0/L1 operator profile summary is archived in [`results/trainbridge_ascend910c_profile.txt`](../../results/trainbridge_ascend910c_profile.txt) (`95.1%` L0 device util; `Conv2D 38.4%`, `BatchNorm 20.7%`, `TransData 17.8%`).

---

## Stage-by-Stage Code Map

| Stage Directory | Core Objective | Key Entrypoints | Verified Result |
| :--- | :--- | :--- | :--- |
| **`01_precision_bf16/`** | Order-alternated 4-card FP32 vs. BF16 replication & TrainBridge profiler export | `train_short.py`, `run_precision_replication.py`, `export_profile.py`, `analyze_precision.py`, `run_precision_pair.sh` | **1.494×** loop speedup, **1.259×** paired whole-run, **4/4** clinical guards pass |
| **`02_mmap_fused_adamw/`** | 2×2 factorial: zero-copy `mmap` dataset cache × `NpuFusedAdamW` vs. matched BF16 | `train_rsi.py`, `run_rsi.py`, `input_cache.py`, `analyze_rsi.py`, `launch_rsi.sh` | **1.334×** whole-run over BF16 (**1.83×** cumulative vs. FP32 `165→90 s`); 4.92 GB cache amortizes Run 2 |
| **`03_progressive_resolution/`** | Progressive spatial resolution (`4+4`, `2+6`, `1+7`, `160→224 px`) | `train_long.py`, `confirm_spatial.py`, `analyze_probe.py`, `report_results.py`, `probe_spatial.sh` | `4+4`: `1.134×` fixed vs. `0.837×` sustained; `1+7`: `1.062×` sustained |
| **`04_bn_counterfactual_and_transition/`** | Kaiming-style frozen-weight BatchNorm counterfactual & checkpoint-fork gradient probes | `state_probe.py`, `run_study.py`, `run_shadow.py`, `probe_gradient.py`, `audit_shadow.py`, `transition_optimizer.py` | Frozen weights + mismatched BN stats trigger **`+0.665` CE shock (`Macro-F1 −23.0 pp`)** at E1, vanishing (`−0.0052`) at E2 |
| **`05_mechanisms_and_gradnorm/`** | Beyond-LR tuning (Adam $\beta_2$, bounded BN, LR ramp, `residual+q70`, GradNorm, E24/E40 horizons) | `mechanisms.py`, `grad_norm.py`, `moment_step_response.py`, `residual_variance_model.py`, `run_opt.py`, `audit_study.py` | Proves E8→E24/E40 sign reversals across LR ramp, `residual+q70`, E2 regrouping & $\beta_2$ |
| **`06_next24_and_native_cann/`** | 23 h Next24 campaign: 12 held-out `ramp-1280` pairs, 128 cold repeat pairs & native CANN format probes | `run_next24.py`, `run_native.py`, `geometry_schedule.py`, `analyze_locked_geometry.py`, `analyze_cold_repeats.py`, `audit_native_layout.py`, `summarize_cann.py` | `P90 = 39.05 s` discrete epoch stopping cliff (`46×` wider than `0.84 s` fixed jitter); `16.36%` exclusive `TransData` (`1.196×` ceiling) |

## Example Commands (on Ascend 910C Node)

```bash
export ASCEND_WORKSPACE=/path/to/your/workspace

# Stage 01: 4-card FP32 vs. BF16 replication & TrainBridge trace export
python src/npu_ascend910c/01_precision_bf16/run_precision_replication.py --help
python src/npu_ascend910c/01_precision_bf16/export_profile.py --help

# Stage 02: Zero-copy mmap cache + NpuFusedAdamW 2x2 factorial
python src/npu_ascend910c/02_mmap_fused_adamw/run_rsi.py --help

# Stage 03: Progressive resolution (4+4 / 2+6 / 1+7)
python src/npu_ascend910c/03_progressive_resolution/confirm_spatial.py --help

# Stage 04: Frozen-weight BatchNorm counterfactual & gradient risk probe
python src/npu_ascend910c/04_bn_counterfactual_and_transition/state_probe.py --help
python src/npu_ascend910c/04_bn_counterfactual_and_transition/run_shadow.py --help

# Stage 05: Beyond-LR mechanisms (Adam beta2, LR ramp, GradNorm)
python src/npu_ascend910c/05_mechanisms_and_gradnorm/run_opt.py --help

# Stage 06: Next24 locked-geometry, 128-pair cold cliff & native CANN layout probe
python src/npu_ascend910c/06_next24_and_native_cann/run_next24.py --help
python src/npu_ascend910c/06_next24_and_native_cann/run_native.py --help
python src/npu_ascend910c/06_next24_and_native_cann/summarize_cann.py --help
```
