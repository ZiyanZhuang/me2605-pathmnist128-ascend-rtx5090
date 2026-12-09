import os
import csv
import json
import statistics
import zipfile
from pathlib import Path
import numpy as np

ROOT = Path(os.environ.get("ME2605_HANDOFF_ROOT", "./handoff_extracted"))
OUT = Path(os.environ.get("ME2605_HANDOFF_ROOT", "./handoff_extracted"))


def metrics_from_cm(cm):
    cm = np.asarray(cm, dtype=np.int64)
    total = int(cm.sum())
    correct = int(np.trace(cm))
    f1s, recs = [], []
    for c in range(cm.shape[0]):
        tp = int(cm[c, c])
        row = int(cm[c, :].sum())
        col = int(cm[:, c].sum())
        f1s.append(2 * tp / (row + col) if (row + col) > 0 else 0.0)
        recs.append(tp / row if row > 0 else 0.0)
    return {
        "total": total,
        "correct": correct,
        "acc": correct / total,
        "macro_f1": float(np.mean(f1s)),
        "recalls": recs,
        "supports": [int(cm[c, :].sum()) for c in range(cm.shape[0])],
        "tps": [int(cm[c, c]) for c in range(cm.shape[0])],
    }


def deep_gpu_holdout():
    print("=== DEEP RTX 5090 HOLDOUT CONFUSION MATRICES ===")
    zpath = ROOT / "archives/ME2605_Integrated_Submission_20261202/Original_Receipts_Local.zip"
    fig_rows = {r["seed"]: r for r in csv.DictReader((ROOT / "sources/ME2605_Integrated_Submission_20261202/figures/gpu_time_quality.raw-data.csv").open(encoding="utf-8-sig"))}
    results = {}
    with zipfile.ZipFile(zpath) as zf:
        for seed in ["1254261719", "2075394856", "122504955", "115149041", "252139603"]:
            d = json.loads(zf.read(f"rtx5090/holdout/me2605-ms-holdout-20261130-v1/seed_{seed}.json").decode("utf-8"))
            cnames = d["class_names"]
            recs = d["records"]
            # Records may be dict or list
            if isinstance(recs, list):
                by_arm = {x.get("arm") or x.get("role") or x.get("label"): x for x in recs}
            else:
                by_arm = recs
            keys = list(by_arm.keys())
            ref_k = next(k for k in keys if "ref" in k.lower() or "lut" in k.lower() or "base" in k.lower())
            cand_k = next(k for k in keys if k != ref_k)
            m_ref = metrics_from_cm(by_arm[ref_k]["confusion_matrix"])
            m_cand = metrics_from_cm(by_arm[cand_k]["confusion_matrix"])
            acc_d = 100.0 * (m_cand["correct"] - m_ref["correct"]) / m_ref["total"]
            f1_d = 100.0 * (m_cand["macro_f1"] - m_ref["macro_f1"])
            rec_d = [100.0 * (m_cand["recalls"][i] - m_ref["recalls"][i]) for i in range(9)]
            worst_i = int(np.argmin(rec_d))
            worst_loss = -rec_d[worst_i]
            fr = fig_rows[seed]
            assert m_ref["total"] == 7180
            assert m_ref["correct"] == int(fr["test_ref_correct"])
            assert m_cand["correct"] == int(fr["test_candidate_correct"])
            assert abs(acc_d - float(fr["test_accuracy_delta_pp"])) < 1e-6
            assert abs(f1_d - float(fr["test_macro_f1_delta_pp"])) < 1e-5
            assert abs(worst_loss - float(fr["largest_recall_loss_pp"])) < 1e-5
            print(
                f"  [PASS] seed={seed}: ref={m_ref['correct']}/7180 ({100*m_ref['acc']:.3f}%), "
                f"cand={m_cand['correct']}/7180 ({100*m_cand['acc']:.3f}%), dAcc={acc_d:+.3f} pp, "
                f"dF1={f1_d:+.3f} pp, worst_class={cnames[worst_i]} ({m_ref['tps'][worst_i]}/{m_ref['supports'][worst_i]} -> "
                f"{m_cand['tps'][worst_i]}/{m_cand['supports'][worst_i]}, {rec_d[worst_i]:+.2f} pp)"
            )
            results[seed] = {
                "ref_correct": m_ref["correct"],
                "cand_correct": m_cand["correct"],
                "ref_acc_pct": 100 * m_ref["acc"],
                "cand_acc_pct": 100 * m_cand["acc"],
                "acc_delta_pp": acc_d,
                "ref_macro_f1_pct": 100 * m_ref["macro_f1"],
                "cand_macro_f1_pct": 100 * m_cand["macro_f1"],
                "f1_delta_pp": f1_d,
                "worst_class_name": cnames[worst_i],
                "worst_class_ref_tp": m_ref["tps"][worst_i],
                "worst_class_cand_tp": m_cand["tps"][worst_i],
                "worst_class_support": m_ref["supports"][worst_i],
                "worst_recall_delta_pp": rec_d[worst_i],
            }
    return results


def deep_npu_precision():
    print("\n=== DEEP ASCEND 910C RAW PRECISION RECEIPTS ===")
    zpath = ROOT / "archives/ME2605_Ascend_20261202/ME2605_Ascend_910C_Evidence_20261202.zip"
    fig_rows = {r["seed"]: r for r in csv.DictReader((ROOT / "sources/ME2605_Integrated_Submission_20261202/figures/npu_precision.raw-data.csv").open(encoding="utf-8-sig"))}
    results = {}
    with zipfile.ZipFile(zpath) as zf:
        for seed in ["2026120201", "2026120202", "2026120203", "2026120204"]:
            r_fp32 = json.loads(zf.read(f"evidence/replicate_02/seed_{seed}/quality_fp32/receipt.json").decode("utf-8"))
            r_bf16 = json.loads(zf.read(f"evidence/replicate_02/seed_{seed}/quality_bf16/receipt.json").decode("utf-8"))
            if seed == "2026120201":
                print("  Raw 910C receipt keys:", sorted(r_fp32.keys()))
                print("  Raw history[0] keys:", sorted(r_fp32["history"][0].keys()))
            fr = fig_rows[seed]
            def get_train_s(rec):
                hist = rec.get("history") or []
                return sum(float(e.get("training_loop_seconds") or 0.0) for e in hist)
            def get_wall_s(rec):
                return float(rec.get("elapsed_seconds") or 0.0)
            def get_setup_s(rec):
                return float(rec.get("setup_seconds") or 0.0)

            fp_tr, bf_tr = get_train_s(r_fp32), get_train_s(r_bf16)
            fp_wl, bf_wl = get_wall_s(r_fp32), get_wall_s(r_bf16)
            print(
                f"  seed={seed}: raw_train=({fp_tr:.3f}/{bf_tr:.3f}) vs csv=({float(fr['fp32_train_s']):.3f}/{float(fr['bf16_train_s']):.3f}) | "
                f"raw_wall=({fp_wl:.3f}/{bf_wl:.3f}) vs csv=({float(fr['fp32_wall_s']):.3f}/{float(fr['bf16_wall_s']):.3f})"
            )
            assert abs(fp_tr - float(fr["fp32_train_s"])) < 1e-3
            assert abs(bf_tr - float(fr["bf16_train_s"])) < 1e-3
            assert abs(fp_wl - float(fr["fp32_wall_s"])) < 1e-3
            assert abs(bf_wl - float(fr["bf16_wall_s"])) < 1e-3
            results[seed] = {
                "raw_fp32_train_s": fp_tr,
                "raw_bf16_train_s": bf_tr,
                "raw_fp32_wall_s": fp_wl,
                "raw_bf16_wall_s": bf_wl,
                "loop_ratio": fp_tr / bf_tr,
                "wall_ratio": fp_wl / bf_wl,
                "device_fp32": r_fp32.get("physical_card") or r_fp32.get("device"),
                "device_bf16": r_bf16.get("physical_card") or r_bf16.get("device"),
            }
    return results


def deep_rsi_and_next24():
    print("\n=== DEEP RSI (mmap x fused) & NEXT24 SUMMARY ===")
    rsi = json.loads((ROOT / "sources/ME2605_Ascend_RSI_20261202/RSI_ANALYSIS.json").read_text(encoding="utf-8"))
    print("  RSI versus_A_summary:", json.dumps(rsi["versus_A_summary"], indent=2))
    print("  RSI offline_cache_seconds:", rsi["offline_cache_seconds"], "amortize:", rsi["estimated_reuses_to_amortize"])

    sn = json.loads((ROOT / "sources/ME2605_Ascend_RSI_Next24_20261206/SUMMARY_NUMBERS.json").read_text(encoding="utf-8"))
    print("  Next24 SUMMARY_NUMBERS keys:", sorted(sn.keys()))
    for k in ["worker_time", "frozen_confirmation", "cold_repeats", "native_recheck", "dose_control", "dual_ce_agreement"]:
        if k in sn:
            print(f"    {k}:", json.dumps(sn[k], ensure_ascii=False)[:400])

    # Check ALL_SEEDS.csv in terminal audit_latest for seed 2026127164 & 2026127184
    zpath = ROOT / "archives/ME2605_Ascend_RSI_Next24_20261206/Next24_Evidence.zip"
    with zipfile.ZipFile(zpath) as zf:
        txt = zf.read("evidence/terminal/audit_latest/ALL_SEEDS.csv").decode("utf-8-sig")
        rows = list(csv.DictReader(txt.splitlines()))
        print(f"  audit_latest/ALL_SEEDS.csv rows: {len(rows)}, cols: {list(rows[0].keys())[:15]}")
        for s in ["2026127164", "2026127184"]:
            hits = [r for r in rows if r.get("seed") == s]
            print(f"  Seed {s} rows in ALL_SEEDS.csv ({len(hits)}):")
            for h in hits:
                print("   ", {k: h[k] for k in ["cohort", "arm", "policy", "target_epoch", "target_seconds", "e3_wce", "e3_legacy_ce", "e3_f1", "e4_f1", "e5_f1", "e4_wall_seconds", "terminal_wce"] if k in h})
    return {"rsi": rsi["versus_A_summary"], "rsi_cache_s": rsi["offline_cache_seconds"], "next24_sn": sn}


def main():
    out = {
        "gpu_holdout": deep_gpu_holdout(),
        "npu_precision": deep_npu_precision(),
        "rsi_and_next24": deep_rsi_and_next24(),
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDEEP RECEIPT AUDIT COMPLETE -> {OUT}")


if __name__ == "__main__":
    main()
