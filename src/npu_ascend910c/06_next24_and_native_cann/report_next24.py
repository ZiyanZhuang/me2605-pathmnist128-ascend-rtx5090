"""Render the verified worker outcomes as a compact research report."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def table(path):
    with path.open(encoding="utf-8-sig",newline="") as s:
        return list(csv.DictReader(s))


def tex(s):
    changes={"\\":r"\textbackslash{}","_":r"\_","%":r"\%","&":r"\&","#":r"\#","{":r"\{","}":r"\}","$":r"\$"}
    return "".join(changes.get(c,c) for c in str(s))


def n(x, digits=5, signed=False):
    if x is None or x=="":
        return "--"
    return format(float(x),f"{'+' if signed else ''}.{digits}f")


def row(values):
    return " & ".join(str(v) for v in values)+r" \\"


def hist(path):
    if not path.exists():
        return {}
    return load(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terminal",type=Path,default=ROOT/"evidence"/"terminal")
    parser.add_argument("--out",type=Path,default=ROOT)
    args=parser.parse_args()
    final=args.terminal
    sources=[("Initial","v1"),("Repeat","v2"),("Continuation","latest")]
    if (final/"audit_native").is_dir():
        sources.append(("Native","native"))
    comparisons=[]
    raw=[]
    plans={}
    for title,source in sources:
        folder=final/f"audit_{source}"
        comparisons.extend({**x,"lane":title} for x in table(folder/"PAIRED_SUMMARY.csv"))
        raw.extend({**x,"lane":title} for x in table(folder/"ALL_SEEDS.csv"))
    parser=load(ROOT/"evidence/CANN_OPERATOR_SUMMARY.json")
    for lane,source in sources:
        root=final/f"raw_{source}"
        for item in sorted(root.glob("**/PLAN.json")):
            if (item.parent/"RESULT.json").is_file():
                plans[lane,item.parent.relative_to(root).as_posix()]=load(item)["arms"]
    v2=load(ROOT/"evidence/v2/INITIAL_RESULT.json")
    q=load(ROOT/"evidence/v2/RELATIVE_STEP_QUALIFICATION.json")
    meta=load(final/"WORKER_TIME.json")
    sel=hist(final/"raw_latest/SELECTION.json") or hist(final/"raw_latest/FROZEN_CONFIRMATION.json")
    locked=hist(final/"LOCKED_GEOMETRY_METRICS.json").get("scopes",{})
    cold=hist(final/"COLD_CALIBRATION.json").get("precision_cold_repeats",{})
    native=hist(final/"raw_native/NATIVE_FORMAT_PROOF.json")
    layout=hist(final/"raw_latest/layout_proof/LAYOUT_PROOF.json")
    geom=hist(final/"raw_latest/GEOMETRY_PROOF.json")
    selected_geom=hist(final/"raw_latest/GEOMETRY_CHOICE.json")
    confirmations=sel.get("independent_confirmation",{})
    promoted={p:[m for m,ok in v["promoted"].items() if ok] for p,v in confirmations.items() if any(v["promoted"].values())}
    terminal=len({(x["lane"],x["round"]) for x in raw})
    nseeds=len({r["seed"] for r in raw})
    changes=sum(r.get("target_epoch")!=r.get("legacy_target_epoch") for r in raw if r["exit_code"]=="0")
    dose_delta=median(q["actual_relative_tail_reductions"])
    v2_data=next(x for x in comparisons if x["lane"]=="Repeat" and "data_window" in x["round"] and x["arm"]=="C")
    first=table(ROOT/"evidence/first_attempt/MATCHED_GEOMETRY.csv")
    a_pairs=[float(row["first_step_median_224_over_160"]) for row in first]
    b_pairs=[row["matched_first_step_ratio"] for row in v2["geometry"]]
    co={label:" ".join(f"({x+1},{v:.5f})" for x,v in enumerate(y))
        for label,y in (("first",a_pairs),("retry",b_pairs))}
    l1=[(name,parser["groups"][key]) for name,key in (
        ("160 / 64","160_b64_l1"),("224 / 64","224_b64_l1"),
        ("160 / 12","160_b12_l1"),("224 / 12","224_b12_l1"))]
    points={k:[] for k in ("screen","held","cold")}
    horizon={(x["lane"],x["round"]):int(x["epoch_budget"]) for x in raw}
    for stats in comparisons:
        if stats["median_target_speedup"] and stats["terminal_ce_delta"]:
            uid=(stats["lane"],stats["round"])
            arms=plans.get(uid,{})
            category="cold" if arms and arms.get("A")==arms.get(stats["arm"]) else (
                "screen" if horizon[uid]<24 else "held")
            points[category].append((float(stats["median_target_speedup"]),float(stats["terminal_ce_delta"])))
    coords={k:" ".join(f"({s:.5f},{d:.6f})" for s,d in v) for k,v in points.items()}
    title=( "Promoted families were "+tex(", ".join(f"{key} ({', '.join(value)})" for key,value in promoted.items()))+"."
            if promoted else "The held-out promotion gate retained zero candidate families." if sel else
            "This interim snapshot precedes the frozen promotion decision.")
    names={
        "none":"", "ramp":"ramp", "reverse":"reordered", "jump":"jump",
        "channels-last":"activation layout", "channels-last-conv":"activation and weight layout",
        "preset-early":"early LR dose", "preset-late":"late LR dose", "shadow":"readback shadow",
        "proportional":"regroup", "epoch-index":"resident indices", "defer-monitor":"deferred readback",
        "ascend-internal":"native internal", "ascend-blocked-input":"blocked input",
    }
    rules=(
        ("system_policy",{"none"}),("geometry_policy",{"none"}),("relative_policy",{"off"}),("data_policy",{"original"})
    )
    def policy(lane,cohort,arm):
        r=plans.get((lane,cohort),{}).get(arm,{})
        return ", ".join(names.get(r[k],r[k]) for k,defaults in rules if k in r and r[k] not in defaults) or "cold reference"
    pair_rows=[row([tex(x["lane"][:1]+" "+x["round"].split("/")[-1]),x["arm"],
                    tex(policy(x["lane"],x["round"],x["arm"])),
                    horizon[x["lane"],x["round"]],f"{x['baseline_e34_count']}/{x['paired_e34_count']}",
                    n(x["median_seconds_saved"],2,True),n(x["median_fixed_speedup"],3),n(x["e8_ce_delta"],5,True),
                    n(x["terminal_ce_delta"],5,True),n(x["terminal_legacy_delta"],5,True),f"{x['terminal_safe']}/{x['pairs']}"])
               for x in comparisons]
    layout_words=""
    if layout:
        routes=layout["qualified"]
        count=len(layout["seed_records"])
        layout_words=(f"The witnessed layout-control screen used {count} paired seeds. "
                      +(f"The short-run gate retained {tex(', '.join(routes))}." if routes else
                        "No layout variant passed the complete short-run gate."))
    geometry_words=""
    if geom:
        geometry_words=(f"The matched three-shape replay retained {geom['intermediate_scale_seeds']}/4 seed checks "
                        "in which the middle-shape first step did not exceed both endpoint medians. "
                        f"The pre-registered first-step shock was seen on {geom['high_224_first_step_seeds']}/4 fresh seeds.")
    if selected_geom.get("recipe"):
        choice=selected_geom["recipe"]["geometry_policy"]
        geometry_words+=f" The exploratory screen nominated {tex(choice)} for independent follow-up."
    native_words=""
    if native:
        results=[]
        for policy_key in ("ascend-internal","ascend-blocked-input"):
            group=[x["candidates"][policy_key] for x in native["records"]]
            valid=[x["timing_ratio"] for x in group if x["input_check"]]
            speed=f", median valid timing ratio {n(median(valid),3)}" if valid else ""
            results.append(f"{names[policy_key].capitalize()} passed the exact-state and numerical screen on {len(valid)}/{len(group)} seeds"+speed)
        native_words="The backend-native postscript used the vendor's internal-format flag and direct input format cast. "
        native_words+=". ".join(results)+". "
        native_words+=(f"The short-run speed gate retained {tex(', '.join(native['qualified']))}. "
                       if native["qualified"] else "The joint numerical and short-run speed gate retained neither variant. ")
        native_words+="Vendor-format timing is an engineering diagnostic with an independent quality requirement."
    locked_rows=[]
    for scope, label in (("frozen_held_out","Frozen confirmation"),("precision_followups","Fixed-recipe precision")):
        block=locked.get(scope,{})
        if block.get("completed_pairs"):
            m=block["measures"]
            locked_rows.append(row([label,block["completed_pairs"],block["censored_targets"],
                f"{block['E3_E4_baseline']}/{block['E3_E4_candidate']}",
                n(m["target_ratio"]["median"],3),n(m["seconds_saved"]["median"],2,True),
                n(m["E24_ce_delta"]["median"],5,True),n(m["E40_ce_delta"]["median"],5,True)]))
    locked_words=[]
    cold_words=[]
    if cold:
        primary=cold["threshold_sensitivity"]["primary"]
        cold_words=[
            "The post-decision schedule produced "+str(cold["seeds"])+" unchanged-recipe pairs across "+
            f"{cold['cohorts']} new cohorts. {primary['different_epochs']}/{primary['observed_pairs']} observed pairs "
            f"confirmed at different epochs and {cold['e34_disagreements']}/{cold['seeds']} differed on E3/E4. "
            f"The median absolute E4 wall difference was {n(cold['metrics']['abs_E4_wall_difference']['median'],2)} s, "
            "and the median absolute first-confirmation difference was "
            f"{n(cold['metrics']['abs_seconds_saved']['median'],2)} s among pairs with both times observed "
            f"(90th percentile {n(cold['metrics']['abs_seconds_saved']['p90'],2)} s).",
            "These unchanged-recipe repeats measure confirmation variability after a cold restore. "
            "They follow the frozen promotion decision and use the same threshold. "
            "An offline grid in the evidence shows sensitivity to nearby thresholds.",
        ]
    held_figure=[]
    held=locked.get("frozen_held_out",{})
    if held.get("completed_pairs"):
        m=held["measures"]
        timing=m["epoch_timing_seconds"]["range"]
        interval=m["target_ratio"]["cluster_bootstrap_95"]
        locked_words=[
            f"The frozen comparison contains {held['completed_pairs']} complete seed pairs across {held['cohorts']} cohorts. "
            f"The median E2 training-loop saving was {n(m['E2_loop_seconds_saved']['median'],2)} s. "
            f"The median matched-epoch wall saving was {n(m['matched_runtime_seconds']['median'],2)} s. "
            f"The confirmation-epoch component ranged from {n(timing[0],2)} to {n(timing[1],2)} s. "
            f"{held['E3_E4_loss']} seeds lost E3/E4 and {held['E3_E4_gain']} gained it.",
        ]
        if "E2_loop_ratio" in m:
            locked_words.insert(0,"The ramp removes 18.10 percent of nominal E2 pixel-steps. "
                "The paired median E2 loop ratio was "+n(m["E2_loop_ratio"]["median"],3)+". "
                "The pixel-step calculation excludes fixed model and validation work.")
        if interval:
            locked_words.append(f"The descriptive cohort-and-seed bootstrap interval for the target ratio was "
                                f"[{n(interval[0],3)}, {n(interval[1],3)}].")
        pair_file=final/"LOCKED_GEOMETRY_PAIRS.csv"
        if pair_file.exists():
            observed=[x for x in table(pair_file) if x["sample_scope"]=="frozen_held_out" and x["seconds_saved"]]
            if observed:
                links=[]
                for i, pair in enumerate(observed,1):
                    a=n(pair["matched_runtime_seconds"],4)
                    c=n(pair["seconds_saved"],4)
                    links.append(fr"\addplot[black!65,thin,forget plot] coordinates {{({i},{a})({i},{c})}};")
                coords_actual=" ".join(f"({i},{n(x['seconds_saved'],4)})" for i,x in enumerate(observed,1))
                coords_matched=" ".join(f"({i},{n(x['matched_runtime_seconds'],4)})" for i,x in enumerate(observed,1))
                labels=",".join(x["seed"][-4:] for x in observed)
                ticks=",".join(str(i) for i in range(1,len(observed)+1))
                held_figure=[
                    r"\par\begin{figure}[!h]\centering\begin{tikzpicture}",
                    r"\begin{axis}[width=.9\linewidth,height=1.55in,grid=major,",
                    fr"xtick={{{ticks}}},xticklabels={{{labels}}},xticklabel style={{font=\scriptsize}},",
                    r"xlabel={Seed suffix},ylabel={Seconds saved},legend columns=2,",
                    r"legend style={at={(.5,1.04)},anchor=south,font=\small}]",
                    *links,
                    r"\addplot[blue!75!black,only marks,mark=*] coordinates {"+coords_matched+r"};",
                    r"\addlegendentry{Matched epochs}",
                    r"\addplot[red!70!black,only marks,mark=diamond*] coordinates {"+coords_actual+r"};",
                    r"\addlegendentry{Actual confirmation}",
                    r"\end{axis}\end{tikzpicture}\caption{Every frozen confirmation pair with both measured target times. "
                    r"Connectors give the change attributable to different confirmation epochs.}\end{figure}",
                ]
    t=meta["total_worker_seconds"]
    hours=int(t)//3600
    minutes=int(t)%3600//60
    unused_minutes=int(meta.get("remaining_worker_seconds",0))//60
    geometry_abstract=""
    if held.get("completed_pairs"):
        geometry_abstract=(
            f"The frozen padding ramp saved {n(held['measures']['E2_loop_seconds_saved']['median'],2)} s in the E2 loop "
            f"and had a {n(held['measures']['target_ratio']['median'],3)} median confirmation-time ratio. "
            f"E3/E4 coverage changed from {held['E3_E4_baseline']} to {held['E3_E4_candidate']} "
            f"of {held['completed_pairs']} pairs. "
        )
    report=[
        r"\documentclass[10pt,letterpaper]{article}",
        r"\usepackage[margin=.75in]{geometry}",
        r"\usepackage[T1]{fontenc}\usepackage{lmodern,microtype,booktabs,longtable,amsmath,hyperref,pgfplots}",
        r"\pgfplotsset{compat=1.18}\hypersetup{hidelinks,pdftitle={Measuring Training Transitions on Ascend 910C},pdfauthor={Ziyan Zhuang}}",
        r"\setlength{\parindent}{0pt}\setlength{\parskip}{5pt}",
        r"\begin{document}\begin{center}",
        r"{\LARGE\bfseries Measuring Training Transitions on Ascend 910C\par}",
        r"{\large Same-checkpoint tests of padding, layout, and optimizer timing\par}",
        r"\smallskip Ziyan Zhuang \quad ME2605 \quad December 2026",
        r"\end{center}\begin{abstract}",
        f"We studied a fixed PathMNIST-128 training split on four physical Ascend 910C cards, across {terminal} completed "
        f"seed-paired cohorts, {nseeds} distinct seeds and {len(raw)} branch outcomes. The manifested worker elapsed "
        f"time was {hours} h {minutes} min within a 24-hour budget. We measured real confirmation time and fixed-budget time "
        "independently. A delayed feedback controller activated on all initial seeds and reduced the measured "
        f"step tail by a median of {100*dose_delta:.2f}\\%, below its pre-registered threshold. "+geometry_abstract+title,
        r"\end{abstract}\section{Protocol and transient mechanism}",
        "The native 128-pixel patch is normalized before zero padding. Baseline training uses a 160 canvas in E1 "
        "and 224 thereafter. All validation uses 224. E1 is shared within each seed. Each continuation is a cold "
        "restore on the same physical card. The workload uses ResNet-18, BF16 forward execution, FP32 optimizer state, "
        r"fused AdamW \cite{adamw}, and 1,407 updates per epoch. Each of four independent seed workers uses one die on a separate card. "
        r"The test split remains sealed.\par",
        r"The primary quality threshold requires WCE $\leq 0.07$ and macro-F1 $\geq 0.985$ at two adjacent validations. "
        "The confirmation time includes measured E1 and continuation wall time. Exact E3/E4 coverage counts those two epochs. "
        r"For validation batch mean losses $\ell_b$ and sizes $n_b$, WCE is $\sum_b n_b\ell_b/\sum_b n_b$. "
        r"The equally weighted legacy reducer is $\sum_b\ell_b/B$. The split has 10,004 examples in 40 batches, including a 20-image tail.\par",
        "An E1 checkpoint and identical minibatch reveal a systematic increase in the first preconditioned loss step on the "
        "224 canvas. The plotted values are within-seed medians across five representative convolution tensors. The two attempts "
        r"reused the same four seeds to repair the initial aggregation, so the two sets of points are technical repeats.\par",
        r"\begin{figure}[!h]\centering\begin{tikzpicture}",
        r"\begin{axis}[width=.72\linewidth,height=1.56in,xmin=.6,xmax=4.4,ymin=.98,ymax=1.31,xtick={1,2,3,4},",
        r"xlabel={Paired seed index},ylabel={224 / 160 relative step},grid=major,legend style={at={(.99,.02)},anchor=south east,legend columns=2}]",
        r"\addplot[gray,dashed,forget plot] coordinates {(.6,1)(4.4,1)};",
        r"\addplot[blue!70!black,only marks,mark=*] coordinates {"+co["first"]+r"};\addlegendentry{Initial}",
        r"\addplot[red!70!black,only marks,mark=diamond*] coordinates {"+co["retry"]+r"};\addlegendentry{Technical retry}",
        r"\end{axis}\end{tikzpicture}\caption{First actual loss-step ratio at a common E1 state and minibatch.}\end{figure}",
        "We record the actual FP32 parameter change with nominal weight decay removed. With nominal learning rate "
        r"$\eta$ and decay $\lambda$, the early and late dose arms apply $s\eta$ with decay $\lambda/s$. "
        "The two 32-update windows use 0.85 for a matched deficit of 4.8 nominal updates under the constant within-epoch LR. "
        "The shadow executes matching readbacks with factor one. The early and late doses reduced their targeted actual-step q90 "
        "by 12.18 and 16.06 percent in the four paired screening seeds. Exact E3/E4 coverage declined from 2/4 to 0/4 for both. "
        "These results locate the transient and show that changing it can alter the quality trajectory.",
        r"\clearpage\section{Measured engineering bounds and controlled comparisons}",
        r"Offline CANN parsing \cite{cann} recovered 24 hardware traces. Device tasks can overlap. "
        "The conversion column integrates event intervals exclusive to TransData and divides by the union of reported kernel intervals.",
        r"\begin{center}\small\begin{tabular}{lrrr}\toprule",
        r"Canvas / batch & Traces & Exclusive conversion & Summed task window \\ \midrule",
        *[row([name,x["count"],n(100*x["median_transdata_exclusive_union_fraction"],2)+r"\%",
              n(x["median_summed_task_seconds"]*1e3,2)+" ms"]) for name,x in l1],
        r"\bottomrule\end{tabular}\end{center}",
        "Full-batch 224 spends 16.36 percent of the median union window exclusively in conversion. "
        "BatchNorm update-gradient and reduce-gradient operators account for 12.91 and 9.35 percent of summed task time, respectively. "
        r"A fixed-other-work calculation on this device scope gives $1/(1-0.1636)\approx1.196$ for full removal. "
        "End-to-end tests include layout preparation, cold recovery, and validation. "+layout_words,
        *([r"\par "+native_words+r"\par"] if native_words else []),
        geometry_words,
        "For the observed data-window diagnostic, the regrouped arm changed E24 WCE by "
        f"{n(v2_data['terminal_ce_delta'],5,True)} and the paired median time saved by {n(v2_data['median_seconds_saved'],2,True)} s. "
        r"The arm kept the original validation membership and preserved every sample of the controlled prefix.\par",
        "The short padding schedules compare a monotonic ramp, a permutation with identical counts per shape, and an abrupt "
        "schedule with identical nominal pixel-step volume. For a 256-step window the latter three use 10,289,152 pixel-steps. "
        r"The locked 1280-step ramp uses 260, 480 and 540 steps at 160, 192 and 224 respectively. "
        r"Validation geometry stays fixed throughout, controlling the train/test geometry issue studied by FixRes \cite{fixres}.",
        r"\begin{figure}[!htb]\centering\begin{tikzpicture}",
        r"\begin{axis}[width=.80\linewidth,height=2.05in,grid=major,xlabel={Median actual target-time ratio A / arm},",
        r"ylabel={Terminal paired WCE change},legend style={at={(.98,.98)},anchor=north east}]",
        *([r"\addplot[red!65!black,only marks,mark=triangle*] coordinates {"+coords["screen"]+r"};\addlegendentry{E8 screens}"] if coords["screen"] else []),
        *([r"\addplot[blue!65!black,only marks,mark=*] coordinates {"+coords["held"]+r"};\addlegendentry{E24 or longer}"] if coords["held"] else []),
        *([r"\addplot[gray,only marks,mark=o] coordinates {"+coords["cold"]+r"};\addlegendentry{Unchanged recipe}"] if coords["cold"] else []),
        r"\end{axis}\end{tikzpicture}\caption{All paired contrasts with observed target times. Positive WCE changes are adverse. "
        r"The evidence records every seed and any censored target.}\end{figure}",
        *([r"\clearpage\section{Independent confirmation and the clock decomposition}",
            r"For baseline $A$ and candidate $C$ with first confirming epochs $i,j$, the measured saving is $T_A(i)-T_C(j)$. "
            r"We split it into averaged matched-epoch runtime and averaged within-arm confirmation changes:",
            r"\begin{align*}D_{\mathrm{run}}&=\tfrac{1}{2}\left([T_A(i)-T_C(i)]+[T_A(j)-T_C(j)]\right)\\"
            r"D_{\mathrm{epoch}}&=\tfrac{1}{2}\left([T_A(i)-T_A(j)]+[T_C(i)-T_C(j)]\right).\end{align*}",
            r"\begin{center}\small\begin{tabular}{lrrrrrrr}\toprule",
            r"Scope & Pairs & Cens. & E3/E4 A/C & Ratio & Saved (s) & E24 WCE & E40 WCE \\ \midrule",
            *locked_rows,r"\bottomrule\end{tabular}\end{center}",
            *locked_words,
            *held_figure,
            r"Promotion uses the three original independent cohorts. E24 and E40 WCE use the pairs reaching each horizon.\par",
            "Seed 2026127164 offers a direct audit. At E3, both arms met the CE limit. The baseline macro-F1 was 0.985733 "
            "and the candidate macro-F1 was 0.983650. Confirmation moved from E4 to E5 and took 24.25 s longer. "
            "The end-of-study WCE for this seed moved from 0.02975 to 0.02887. In seed 2026127184, "
            "E4 and E5 F1 fell below threshold and confirmation moved from E4 to E7, taking 82.99 s longer.",
            ] if locked_rows else []),
        *([r"\subsection{Unchanged-recipe confirmation variability}",*cold_words] if cold_words else []),
        r"\section{Verification and contributions}",
        f"Independent scoring found {changes} first-target epoch discrepancies between CE reducers. "
        "The project owner set the resource envelope, hypotheses and endpoints, including same-card pairing, early sustained "
        "quality and dual CE. AI assisted design refinement, execution, recovery, arithmetic checks and drafting. "
        "The accompanying worksheet links the key decisions and manual calculations to the original receipts.",
        *([f"The completed campaign retained {unused_minutes} whole minutes of worker budget. "
           "The remaining window fell below the reserved cost for another complete E24 pair cohort, "
           "and the native-format screen supplied no candidate for its conditional E8 follow-up."] if native else []),
        r"\clearpage\section{All completed paired contrasts}",
        r"{\tiny\setlength{\tabcolsep}{3.1pt}\begin{longtable}{@{}p{1.32in}lp{1.0in}rrrrrrrr@{}}\toprule",
        r"Cohort & Arm & Policy & Ep & E3/E4 A/X & Saved (s) & Fixed & E8 WCE & End WCE & End legacy & Safe \\ \midrule\endfirsthead",
        r"\toprule Cohort & Arm & Policy & Ep & E3/E4 A/X & Saved (s) & Fixed & E8 WCE & End WCE & End legacy & Safe \\ \midrule\endhead",
        *pair_rows,r"\bottomrule\end{longtable}}",
        "Time ratios use within-seed A as numerator. Negative WCE change means lower loss. "
        "E3/E4 gives the count for baseline A and the listed arm. Cohort prefixes I, R, C and N identify initial, retry, "
        "continuation and native-format diagnostic. The evidence bundle contains the full numerical records.",
        r"\begin{thebibliography}{5}\small",
        r"\bibitem{adamw} I. Loshchilov and F. Hutter. Decoupled Weight Decay Regularization. ICLR, 2019. \href{https://arxiv.org/abs/1711.05101}{arXiv:1711.05101}.",
        r"\bibitem{fixres} H. Touvron et al. Fixing the Train-Test Resolution Discrepancy. NeurIPS, 2019. \href{https://arxiv.org/abs/1906.06423}{arXiv:1906.06423}.",
        r"\bibitem{cann} Huawei. CANN 8.5.0 profiling tools. \href{https://www.hiascend.com/doc_center/source/en/canncommercial/850/devaids/profiling/atlasprofiling_16_0026.html}{Offline profile data parsing and export}.",
        r"\end{thebibliography}\end{document}",
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"Next24_Study.tex").write_text("\n".join(report)+"\n",encoding="utf-8")
    metrics={"distinct_seeds":nseeds,"branch_outcomes":len(raw),"cohorts":terminal,
             "legacy_target_epoch_disagreements":changes,"promoted":promoted,"locked_geometry":locked,
             "cold_calibration":cold,
             "worker_seconds":t,"conditions_by_scope":dict(Counter(x["lane"] for x in raw))}
    (args.out/"SUMMARY_NUMBERS.json").write_text(json.dumps(metrics,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()

