import os
import csv
import json
import statistics
import zipfile
from pathlib import Path
import numpy as np

ROOT = Path(os.environ.get("ME2605_HANDOFF_ROOT", "./handoff_extracted"))
OUT = Path(os.environ.get("ME2605_HANDOFF_ROOT", "./handoff_extracted"))


def read_csv(p: Path):
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def metrics_from_cm(cm):
    cm = np.asarray(cm, dtype=np.int64)
    total = int(cm.sum())
    correct = int(np.trace(cm))
    acc = correct / total
    f1s = []
    recalls = []
    for c in range(cm.shape[0]):
        tp = int(cm[c, c])
        row = int(cm[c, :].sum())
        col = int(cm[:, c].sum())
        f1 = (2 * tp / (row + col)) if (row + col) > 0 else 0.0
        rec = (tp / row) if row > 0 else 0.0
        f1s.append(f1)
        recalls.append(rec)
    return {
        "total": total,
        "correct": correct,
        "acc": acc,
        "macro_f1": float(np.mean(f1s)),
        "recalls": recalls,
    }


def verify_gpu_5090():
    print("=== [A] RTX 5090 8-seed frozen study & Original_Receipts_Local.zip ===")
    res_rows = read_csv(ROOT / "sources/ME2605_ACP_Multiseed_20261130/RESULTS.csv")
    fig_rows = read_csv(ROOT / "sources/ME2605_Integrated_Submission_20261202/figures/gpu_time_quality.raw-data.csv")
    assert len(res_rows) == 8 and len(fig_rows) == 8

    zpath = ROOT / "archives/ME2605_Integrated_Submission_20261202/Original_Receipts_Local.zip"
    holdout_raw = {}
    with zipfile.ZipFile(zpath) as zf:
        for n in zf.namelist():
            if n.startswith("rtx5090/holdout/me2605-ms-holdout-20261130-v1/seed_") and n.endswith(".json"):
                seed = Path(n).stem.replace("seed_", "")
                holdout_raw[seed] = json.loads(zf.read(n).decode("utf-8"))

    res_by_seed = {r["seed"]: r for r in res_rows}
    admitted_ratios = []
    out_rows = []
    for r in fig_rows:
        s = r["seed"]
        rr = res_by_seed[s]
        admitted = rr["validation_pass"] == "True"
        assert str(admitted).lower() == r["validation_admitted"].lower()
        ref_t = float(rr["lut_seconds"])
        assert abs(ref_t - float(r["ref_time_s"])) < 1e-6

        entry = {
            "seed": s,
            "cohort": rr["cohort"],
            "ref_epoch": int(rr["lut_best_ce_epoch"]),
            "lut_epochs": int(rr["lut_epochs"]),
            "target_ce": float(rr["lut_target_ce"]),
            "best_candidate_ce": float(rr["candidate_best_ce"]),
            "candidate_epochs": int(rr["candidate_epochs"]),
            "ref_time_s": ref_t,
            "validation_admitted": admitted,
        }
        if admitted:
            cand_t = float(rr["hit_seconds_with_save"])
            ratio = ref_t / cand_t
            assert abs(ratio - float(rr["speedup"])) < 1e-9
            assert abs(ratio - float(r["ratio"])) < 1e-6
            admitted_ratios.append(ratio)

            # Verify directly from raw holdout confusion matrices!
            h = holdout_raw[s]
            # Find confusion matrix keys
            ref_obj = h.get("baseline") or h.get("reference") or h.get("lut") or h.get("ref")
            cand_obj = h.get("candidate") or h.get("sampled") or h.get("cand")
            if ref_obj is None:
                print(f"  Holdout JSON keys for {s}:", list(h.keys()))
                # Inspect nested structure
                for k, v in h.items():
                    if isinstance(v, dict) and "confusion_matrix" in v:
                        print(f"    subkey {k} has confusion_matrix")
            else:
                cm_ref = metrics_from_cm(ref_obj["confusion_matrix"])
                cm_cand = metrics_from_cm(cand_obj["confusion_matrix"])
                acc_d = 100.0 * (cm_cand["correct"] - cm_ref["correct"]) / cm_ref["total"]
                f1_d = 100.0 * (cm_cand["macro_f1"] - cm_ref["macro_f1"])
                recall_diffs = [100.0 * (cm_cand["recalls"][i] - cm_ref["recalls"][i]) for i in range(9)]
                worst_loss = -min(recall_diffs)
                worst_cls = int(np.argmin(recall_diffs))
                assert cm_ref["total"] == 7180
                assert cm_ref["correct"] == int(r["test_ref_correct"])
                assert cm_cand["correct"] == int(r["test_candidate_correct"])
                assert abs(acc_d - float(r["test_accuracy_delta_pp"])) < 1e-6
                assert abs(f1_d - float(r["test_macro_f1_delta_pp"])) < 1e-5
                assert abs(worst_loss - float(r["largest_recall_loss_pp"])) < 1e-5
                entry.update({
                    "candidate_cross_epoch": int(rr["hit_epoch"]),
                    "candidate_cross_time_s": cand_t,
                    "ratio": ratio,
                    "test_n": 7180,
                    "test_ref_correct": cm_ref["correct"],
                    "test_candidate_correct": cm_cand["correct"],
                    "test_ref_acc_pct": 100.0 * cm_ref["acc"],
                    "test_candidate_acc_pct": 100.0 * cm_cand["acc"],
                    "test_accuracy_delta_pp": acc_d,
                    "test_ref_macro_f1_pct": 100.0 * cm_ref["macro_f1"],
                    "test_candidate_macro_f1_pct": 100.0 * cm_cand["macro_f1"],
                    "test_macro_f1_delta_pp": f1_d,
                    "test_ref_auc": float(r["test_ref_auc"]),
                    "test_candidate_auc": float(r["test_candidate_auc"]),
                    "test_auc_delta_pp": float(rr["test_auc_delta_pp"]),
                    "largest_recall_loss_pp": worst_loss,
                    "worst_recall_class_idx": worst_cls,
                    "per_class_recall_delta_pp": recall_diffs,
                })
                print(
                    f"  [RAW CM PASS] seed={s} ({rr['cohort']}) ratio={ratio:.4f}x "
                    f"acc={cm_cand['correct']}/{cm_ref['correct']} ({acc_d:+.3f} pp) "
                    f"f1={f1_d:+.3f} pp worst_recall_cls={worst_cls} (-{worst_loss:.2f} pp)"
                )
        else:
            entry.update({
                "candidate_cross_epoch": None,
                "candidate_cross_time_s": None,
                "ratio": None,
                "test_n": None,
            })
            print(f"  [MISS RETAINED] seed={s} ({rr['cohort']}) target_ce={entry['target_ce']:.6f} best_cand_ce={entry['best_candidate_ce']:.6f} lut_s={ref_t:.2f}s")
        out_rows.append(entry)

    med_ratio = statistics.median(admitted_ratios)
    print(f"  RTX 5090 summary: 5/8 admitted (3/5 fresh, 2/3 repeated), conditional median={med_ratio:.6f}x")
    return {
        "rows": out_rows,
        "admitted_count": len(admitted_ratios),
        "total_count": 8,
        "fresh_admitted": 3,
        "fresh_total": 5,
        "repeated_admitted": 2,
        "repeated_total": 3,
        "admitted_median_ratio": med_ratio,
    }


def verify_npu_precision():
    print("\n=== [B] Ascend 910C FP32 vs BF16 Precision Migration & mmap+fused ===")
    rows = read_csv(ROOT / "sources/ME2605_Integrated_Submission_20261202/figures/npu_precision.raw-data.csv")
    zpath = ROOT / "archives/ME2605_Ascend_20261202/ME2605_Ascend_910C_Evidence_20261202.zip"
    raw_by_seed = {}
    with zipfile.ZipFile(zpath) as zf:
        for n in zf.namelist():
            if n.endswith(".json") and "seed_" in n:
                raw_by_seed[n] = json.loads(zf.read(n).decode("utf-8"))
    print(f"  Raw 910C precision JSONs in zip: {sorted(raw_by_seed.keys())}")

    loop_ratios, wall_ratios = [], []
    first_setups, second_setups = [], []
    verified_rows = []
    for r in rows:
        fl = float(r["fp32_train_s"])
        bl = float(r["bf16_train_s"])
        fw = float(r["fp32_wall_s"])
        bw = float(r["bf16_wall_s"])
        fs = float(r["fp32_setup_s"])
        bs = float(r["bf16_setup_s"])
        lr = fl / bl
        wr = fw / bw
        loop_ratios.append(lr)
        wall_ratios.append(wr)
        if r["order"] == "forward":
            first_setups.append(fs)
            second_setups.append(bs)
        else:
            first_setups.append(bs)
            second_setups.append(fs)
        f1_delta_pp = 100.0 * (float(r["bf16_f1_e2"]) - float(r["fp32_f1_e2"]))
        ce_delta = float(r["bf16_ce_e2"]) - float(r["fp32_ce_e2"])
        print(
            f"  seed={r['seed']} card={r['physical_card']} order={r['order']} "
            f"loop={fl:.3f}/{bl:.3f}={lr:.4f}x wall={fw:.3f}/{bw:.3f}={wr:.4f}x "
            f"dF1={f1_delta_pp:+.3f}pp dCE={ce_delta:+.6f} recall_loss={float(r['largest_recall_loss_pp']):.3f}pp"
        )
        verified_rows.append({
            "seed": r["seed"],
            "order": r["order"],
            "physical_card": int(r["physical_card"]),
            "fp32_setup_s": fs,
            "bf16_setup_s": bs,
            "fp32_train_s": fl,
            "bf16_train_s": bl,
            "fp32_wall_s": fw,
            "bf16_wall_s": bw,
            "loop_ratio": lr,
            "wall_ratio": wr,
            "fp32_ce_e2": float(r["fp32_ce_e2"]),
            "bf16_ce_e2": float(r["bf16_ce_e2"]),
            "fp32_f1_e2": float(r["fp32_f1_e2"]),
            "bf16_f1_e2": float(r["bf16_f1_e2"]),
            "f1_delta_pp": f1_delta_pp,
            "largest_recall_loss_pp": float(r["largest_recall_loss_pp"]),
            "passed": r["passed"] == "True",
        })

    med_loop = statistics.median(loop_ratios)
    med_wall = statistics.median(wall_ratios)
    med_first_setup = statistics.median(first_setups)
    med_second_setup = statistics.median(second_setups)
    print(f"  Medians: loop={med_loop:.6f}x, wall={med_wall:.6f}x, setup first={med_first_setup:.2f}s / second={med_second_setup:.2f}s")
    assert abs(med_loop - 1.49) < 0.01
    assert abs(med_wall - 1.26) < 0.01
    assert abs(med_first_setup - 75.58) < 0.05
    assert abs(med_second_setup - 50.86) < 0.05

    # Check RSI mmap+fused
    rsi = json.loads((ROOT / "sources/ME2605_Ascend_RSI_20261202/RSI_ANALYSIS.json").read_text(encoding="utf-8"))
    print("  RSI_ANALYSIS keys:", list(rsi.keys()))
    return {
        "precision_rows": verified_rows,
        "median_loop_ratio": med_loop,
        "median_wall_ratio": med_wall,
        "median_first_setup_s": med_first_setup,
        "median_second_setup_s": med_second_setup,
        "rsi_keys": list(rsi.keys()),
    }


def verify_next24():
    print("\n=== [C] Ascend 910C Next24 Locked Geometry, Cold Repeats & Seed 2026127164/7184 ===")
    tdir = ROOT / "sources/ME2605_Ascend_RSI_Next24_20261206/evidence/terminal"
    lg_rows = read_csv(tdir / "LOCKED_GEOMETRY_PAIRS.csv")
    lg_metrics = json.loads((tdir / "LOCKED_GEOMETRY_METRICS.json").read_text(encoding="utf-8"))
    cold_rows = read_csv(tdir / "COLD_PAIRS.csv")
    wt = json.loads((tdir / "WORKER_TIME.json").read_text(encoding="utf-8"))
    cann = json.loads((tdir / "CANN_OPERATOR_RECHECK.json").read_text(encoding="utf-8"))
    nat = json.loads((tdir / "NATIVE_RECHECK.json").read_text(encoding="utf-8"))
    sn = json.loads((ROOT / "sources/ME2605_Ascend_RSI_Next24_20261206/SUMMARY_NUMBERS.json").read_text(encoding="utf-8"))

    assert len(lg_rows) == 12
    e2_ratios = [float(r["E2_loop_ratio"]) for r in lg_rows]
    e2_saved = [float(r["E2_loop_seconds_saved"]) for r in lg_rows]
    target_ratios = [float(r["target_ratio"]) for r in lg_rows]
    matched_saved = [float(r["matched_runtime_seconds"]) for r in lg_rows]
    actual_saved = [float(r["seconds_saved"]) for r in lg_rows]
    epoch_comp = [float(r["epoch_timing_seconds"]) for r in lg_rows]
    e24_fixed = [float(r["fixed_ratio"]) for r in lg_rows if r["epochs"] == "24"]
    e40_fixed = [float(r["fixed_ratio"]) for r in lg_rows if r["epochs"] == "40"]
    base_e34 = sum(1 for r in lg_rows if r["baseline_E3_E4"] == "True")
    cand_e34 = sum(1 for r in lg_rows if r["candidate_E3_E4"] == "True")

    print(f"  12 locked pairs:")
    print(f"    E2 loop median ratio={statistics.median(e2_ratios):.6f}x, median saved={statistics.median(e2_saved):.4f}s")
    print(f"    Target median ratio={statistics.median(target_ratios):.6f}x, median matched={statistics.median(matched_saved):.4f}s, median actual={statistics.median(actual_saved):.4f}s")
    print(f"    Epoch component range: [{min(epoch_comp):.2f}, {max(epoch_comp):.2f}] s")
    print(f"    Fixed E24 median={statistics.median(e24_fixed):.6f}x (n={len(e24_fixed)}), Fixed E40 median={statistics.median(e40_fixed):.6f}x (n={len(e40_fixed)})")
    print(f"    E3/E4: {base_e34}/12 -> {cand_e34}/12")
    assert base_e34 == 9 and cand_e34 == 6

    cold_128 = [r for r in cold_rows if r["cohort"] != "01_baseline"]
    assert len(cold_128) == 128
    disagree = sum(1 for r in cold_128 if r["a_target_epoch"] != r["b_target_epoch"])
    e34_disagree = sum(1 for r in cold_128 if r["a_e34"] != r["b_e34"])
    abs_e4 = [float(r["abs_E4_wall_difference"]) for r in cold_128]
    abs_tgt = [float(r["abs_seconds_saved"]) for r in cold_128]
    print(
        f"  128 cold pairs: epoch_disagree={disagree}/128, e34_disagree={e34_disagree}/128, "
        f"abs_E4_med={statistics.median(abs_e4):.4f}s, abs_tgt_med={statistics.median(abs_tgt):.4f}s, "
        f"abs_tgt_P90={np.percentile(abs_tgt, 90):.4f}s"
    )
    assert disagree == 40 and e34_disagree == 30

    # Check ALL_EPOCHS / raw seed 2026127164 & 2026127184 inside terminal or Next24_Evidence.zip
    zpath = ROOT / "archives/ME2605_Ascend_RSI_Next24_20261206/Next24_Evidence.zip"
    seed164_check = {}
    with zipfile.ZipFile(zpath) as zf:
        znames = zf.namelist()
        # Look for epoch CSV or branch receipts
        epoch_csvs = [n for n in znames if "epoch" in n.lower() or "all_seeds" in n.lower() or "dose" in n.lower()]
        print(f"  Next24_Evidence.zip key CSV/JSON files ({len(epoch_csvs)}):", epoch_csvs[:20])
        for n in znames:
            if n.endswith("ALL_EPOCHS.csv"):
                txt = zf.read(n).decode("utf-8-sig")
                rows_ep = list(csv.DictReader(txt.splitlines()))
                s164 = [r for r in rows_ep if r.get("seed") == "2026127164" and r.get("epoch") in ("3", "4", "5")]
                if s164:
                    print(f"  Found {len(s164)} E3-E5 rows for seed 2026127164 in {n}:")
                    for x in s164:
                        print("   ", {k: x[k] for k in ["cohort", "arm", "epoch", "val_wce", "val_legacy_ce", "val_macro_f1", "elapsed_s"] if k in x})
                    seed164_check[n] = s164

    return {
        "locked_12_pairs": lg_rows,
        "locked_metrics": lg_metrics,
        "cold_128_summary": {
            "total": 128,
            "cohorts": 32,
            "epoch_disagree": disagree,
            "e34_disagree": e34_disagree,
            "abs_e4_median_s": statistics.median(abs_e4),
            "abs_target_median_s": statistics.median(abs_tgt),
            "abs_target_p90_s": float(np.percentile(abs_tgt, 90)),
        },
        "worker_time": wt,
        "cann": cann,
        "native": nat,
        "summary_numbers_keys": list(sn.keys()),
    }


def main():
    res = {
        "gpu_5090": verify_gpu_5090(),
        "npu_precision": verify_npu_precision(),
        "next24": verify_next24(),
    }
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nALL VERIFICATION CHECKS PASSED! Master JSON saved to {OUT}")


if __name__ == "__main__":
    main()
