"""Render the post-run gradient-norm paper and human-checkable summary."""

import argparse
import csv
from pathlib import Path
from statistics import median

from analyze_precision import read_json
from seal_grad import ROOT


def read_table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def n(value, digits=3, signed=False):
    return ("--" if value is None else format(value, f"{'+' if signed else ''}.{digits}f"))


def tex_row(values):
    return " & ".join(values) + r" \\"


def main(out):
    audit = read_json(out / "AUDIT.json")
    pins = read_json(ROOT / "GRAD_PREFLIGHT.json")["e2_receipts"]
    proof = next(r for r in pins["q70"]["proofs"] if r["coefficient"] < 1)
    counts, rounds = audit["counts"], audit["rounds"]
    endpoints = read_table(out / "ALL_SEEDS.csv")
    tracked = read_table(out / "TRANSITION_NORMS.csv")
    epoch_data = read_table(out / "ALL_EPOCHS.csv")
    screen = [r for r in endpoints if r["round"].split("_",1)[1] in {"clip_screen","clip_replication"}]
    pair_by_seed = {(r["round"],r["seed"],r["arm"]):r for r in screen}
    paired_times, dot_centers = [], []
    for axis, tag in ((1,"D"),(2,"C")):
        differences = []
        for row in screen:
            if row["arm"] == tag:
                base = pair_by_seed[(row["round"],row["seed"],"B")]
                if row["target_seconds"] and base["target_seconds"]:
                    delta = float(row["target_seconds"]) - float(base["target_seconds"])
                    differences.append(delta)
                    offset = .045 * ((len(differences)-1) % 4 - 1.5)
                    paired_times.append((delta,axis+offset))
        if differences:
            dot_centers.append((median(differences),axis))
    e2_pairs = {(r["round"],r["seed"],r["arm"]):float(r["loop_seconds"]) for r in epoch_data
                if r["epoch"]=="2" and r["round"].split("_",1)[1] in {"clip_screen","clip_replication"}}
    overhead = [seconds-e2_pairs[(r,seed,"A")] for (r,seed,tag),seconds in e2_pairs.items()
                if tag=="B" and (r,seed,"A") in e2_pairs]
    shifts = [float(r["transition_ratio"]) for r in tracked if (r["round"],r["seed"],r["arm"]) in pair_by_seed
              and r["arm"]=="B"]
    rates = {k: [int(r["E2_clip_count"])/int(r["E2_clip_eligible"]) for r in tracked if r["policy"]==k
                 and (r["round"],r["seed"],r["arm"]) in pair_by_seed] for k in ("q90","q70")}
    removed = {k: [float(r["window_squared_norm_removed_fraction"]) for r in tracked if r["policy"]==k
                   and (r["round"],r["seed"],r["arm"]) in pair_by_seed] for k in ("q90","q70")}
    promotion = {k: (s["promoted_timing"],s["promoted_quality"]) for k,s in audit["selection"]["policies"].items()}
    choice = read_json(ROOT/"evidence/study_01/CLIP_CHOICE.json")["follow_up"]["grad_policy"]
    summary = [k for k,(timing,quality) in promotion.items() if timing or quality]
    verdict = ("The frozen promotion rule retained " + ", ".join(summary) + "." if summary else
               "The frozen rule promoted neither clipping policy.")

    facts = [
        f"The four physical cards completed {len(rounds)} cohorts, {audit['original_seed_count']} seeds and "
        f"{counts['trajectory_count']} trajectories. Worker elapsed time was {audit['worker_elapsed_seconds']/60:.2f} minutes.",
        f"Across the two prespecified cohorts, the median E2 training-loop difference for telemetry only minus "
        f"the uninstrumented branch was {n(median(overhead),3,True)} s. In the instrumented control the median "
        f"ratio of E2 first-32 to E1 last-32 pre-clip norms was {median(shifts):.3f}. The comparison samples "
        "different batches and starts E2 from a more trained model.",
        f"Median clipped shares of the 224 eligible updates were {100*median(rates['q90']):.1f}% for q90 and "
        f"{100*median(rates['q70']):.1f}% for q70 across the two cohorts. "
        f"The median fractions of raw squared-norm mass removed were {100*median(removed['q90']):.1f}% and "
        f"{100*median(removed['q70']):.1f}%, respectively.",
        verdict + f" The prespecified factorial and durability replays used {choice}. "
        f"Changing the CE reducer changed the first observed target epoch in {counts['legacy_target_changes']} trajectories.",
    ]
    chart_values = (
        " ".join(f"({x:.6f},{y:.6f})" for x,y in paired_times),
        " ".join(f"({x:.6f},{y:.6f})" for x,y in dot_centers),
    )
    rows = []
    for i, block in enumerate(rounds,1):
        ref = "B" if block["matched_monitor_contrasts"] else "A"
        for tag, arm in block["arms"].items():
            if arm["grad_policy"] not in {"q90","q70"}:
                continue
            values = (block["matched_monitor_contrasts"] if ref=="B" else block["contrasts"])[tag]
            label = arm["grad_policy"] + (" + residual" if arm["residual"]!="none" else "")
            rows.append([str(i),str(block["epochs"]),label,ref,f"{values['e34_passes']}/4",
                         n(values["seconds_saved"],2,True),n(values["full_speedup"]),n(values["ce_delta"],5,True),
                         f"{values['terminal_passes']}/4"])

    factorial = next((r["factorial_interaction"] for r in rounds if r["factorial_interaction"]), {})
    ds = [x["target_seconds"] for x in factorial.values() if x["target_seconds"] is not None]
    dc = [x["weighted_ce"] for x in factorial.values()]
    cross = (f"In the residual factorial, the median paired interaction $(D-B)-(C-A)$ was "
             f"{n(median(ds) if ds else None,2,True)} s for actual target time and "
             f"{n(median(dc) if dc else None,5,True)} for weighted CE. "
             f"The target-time contrast used {len(ds)}/4 seeds.") if factorial else "The budget did not admit a complete residual factorial."
    if factorial:
        by_seed = {(r["seed"],r["arm"]):r for r in endpoints if r["round"].endswith("_residual_factorial")}
        control_ce, control_time = [], []
        for seed in factorial:
            b,d = (by_seed[(str(seed),tag)] for tag in "BD")
            control_ce.append(float(d["terminal_weighted_ce"])-float(b["terminal_weighted_ce"]))
            if b["target_seconds"] and d["target_seconds"]:
                control_time.append(float(d["target_seconds"])-float(b["target_seconds"]))
        block = next(r for r in rounds if r["name"]=="residual_factorial")
        cross += (f" Adding clipping to the ramp changed E8 weighted CE by {n(median(control_ce),5,True)} "
                  f"and target time by {n(median(control_time) if control_time else None,2,True)} s. "
                  f"Terminal passes against the common monitored reference changed from "
                  f"{block['contrasts']['B']['terminal_passes']}/4 to {block['contrasts']['D']['terminal_passes']}/4.")
    long = max(rounds,key=lambda r:r["epochs"])
    late = ""
    if long["epochs"] > 8 and "C" in long["matched_monitor_contrasts"]:
        a,b = long["contrasts"]["C"],long["matched_monitor_contrasts"]["C"]
        late = (f"The {long['epochs']}-epoch cohort passed q70 in {a['e8_quality_passes']}/4 and "
                f"{b['e8_quality_passes']}/4 pairs at E8 against the uninstrumented and instrumented reference. "
                f"At its terminal epoch those counts were {a['terminal_passes']}/4 and {b['terminal_passes']}/4.")
    md = ["# Gradient-norm transition study","","\n\n".join(facts),"",
          "| Cohort | Epochs | Policy | Reference | E3/E4 | Seconds saved | Fixed ratio | CE change | Terminal |",
          "|---:|---:|---|:---:|---:|---:|---:|---:|---:|",
          *["| "+" | ".join(row)+" |" for row in rows],"",cross.replace("$",""),"",late,"",
          "Positive seconds saved favor the candidate. A and B are named in the run plan for every cohort. "
          "See the individual timing and quality rows for all seeds.", ""]
    (out/"REPORT.md").write_text("\n".join(md),encoding="utf-8")

    latex = [r"\documentclass[10pt,letterpaper]{article}",r"\usepackage[margin=.78in]{geometry}",
             r"\usepackage[T1]{fontenc}\usepackage{lmodern,microtype,amsmath,booktabs,pgfplots}",
             r"\pgfplotsset{compat=1.18}\usepackage[hidelinks]{hyperref}",r"\setlength{\parindent}{0pt}",
             r"\setlength{\parskip}{5pt}",r"\begin{document}",r"\begin{center}",
             r"{\LARGE\bfseries Gradient Norm at the Training-Geometry Switch\par}",
             r"{\large A two-hour, four-card Ascend 910C study\par}",
             r"Ziyan Zhuang \quad ME2605 \quad December 2026",r"\end{center}",
             r"\section{Question and mathematical mechanism}",
             r"Let $c_t=\min(1,\tau/(\lVert g_t\rVert_2+10^{-6}))$ after the shared E1 fork. "
             r"Uniform clipping preserves gradient direction and removes $(1-\beta_2)(1-c_t^2)g_{t,i}^2$ "
             r"from the new second-moment input for coordinate $i$. It also changes the first-moment input. "
             r"Inherited moments can offset or reverse a one-step change in the preconditioned update "
             r"\cite{adam}. The experiment measures this intervention independently of telemetry cost.",
             r"\section{Matched design}",
             "PathMNIST-128 uses fixed train and validation subsets, a common E1 checkpoint within seed, "
             "and an identical post-fork order across arms. Padding switches from 160 to 224 after E1. "
             "BF16 forward uses FP32 gradients. Each instrumented branch measures all parameter gradient norms "
             "after backward and before an update. The first 32 E2 updates provide its causal threshold. "
             "Clip during updates 33--256 only, using the nearest-rank 90th or 70th percentile of this prefix. "
             "Telemetry is deferred apart from the one calibration readback. "
             r"Target time requires two consecutive validations with $\mathrm{F1}_{macro}\geq0.985$ "
             r"and sample-weighted $\mathrm{CE}\leq0.07$. The archive includes the legacy equal-batch CE.",
             f"The real-data proof measured {proof['raw']:.6f} before clipping and "
             f"{proof['observed_post']:.6f} after multiplication by {proof['coefficient']:.6f}. "
             "This checked the actual scaler application independently of timing.",
             r"\section{Results}",*[s.replace("%",r"\%") + "\n" for s in facts],
             r"\begin{figure}[!htb]\centering",
             r"\begin{tikzpicture}\begin{axis}[width=.84\linewidth,height=1.45in,font=\small,grid=major,"
             r"ytick={1,2},yticklabels={q70,q90},ymin=.55,ymax=2.45,xlabel={Paired candidate minus telemetry target time (s)}]",
             r"\addplot[gray,dashed] coordinates {(0,.55)(0,2.45)};",
             r"\addplot[blue!65!black,only marks,mark=*] coordinates {"+chart_values[0]+"};",
             r"\addplot[red!65!black,only marks,mark=diamond*,mark size=2.8] coordinates {"+chart_values[1]+"};",
             r"\end{axis}\end{tikzpicture}",
             r"\caption{All observed pairs in the two prespecified eight-epoch cohorts. Diamonds mark medians. "
             r"Positive values denote later sustained quality.}",r"\end{figure}",
             r"\clearpage",r"\section{Replication, interaction and terminal quality}",
             r"\begin{center}\small\begin{tabular}{@{}rrllrrrrr@{}}\toprule "
             r"Cohort & Epochs & Policy & Ref. & E3/E4 & Saved (s) & Fixed $\times$ & $\Delta$CE & Terminal \\ \midrule",
             *[tex_row(row) for row in rows],r"\bottomrule\end{tabular}\end{center}",cross,late,
             r"If a global scale multiplies both the causal calibration prefix and later norms, the quantile "
             r"scales with it. Apart from the small denominator constant, the clipping coefficient is invariant. "
             r"This limits an explanation of the interaction based on overall norm scale alone.",
             "Censored targets remain in the seed table. The fixed-budget ratio includes shared E1 training, "
             "checkpoint readback and validation. E8 quality and terminal quality are both required in complete late cohorts.",
             r"\section{Human review and evidence}",
             "The project owner selected the gradient-norm question, compute budget and previous experimental controls. "
             "AI assisted with derivation, implementation, job execution and evidence analysis. The author can verify "
             "the raw norm, coefficient, threshold, shared checkpoint, both CE reducers and paired timing against the receipts.",
             r"\begin{thebibliography}{2}\small",
             r"\bibitem{adam} D. P. Kingma and J. Ba. Adam. ICLR, 2015. \href{https://arxiv.org/abs/1412.6980}{arXiv:1412.6980}.",
             r"\bibitem{clip} PyTorch. \href{https://github.com/pytorch/pytorch/blob/v2.7.1/torch/nn/utils/clip_grad.py}{Gradient clipping implementation, v2.7.1}.",
             r"\end{thebibliography}\end{document}"]
    (out/"GradNorm_Study.tex").write_text("\n".join(latex)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("derived", type=Path)
    main(parser.parse_args().derived.resolve())
