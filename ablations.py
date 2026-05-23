"""Ablation: replay SVR-MAD on the exhaustive d=1 substrate with the
per-receiver commit gate swapped to a mean post-debate signal threshold.
Output: stdout matched-token table + figures/ablation.{pdf,png}."""
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_loader import non_unanimous_qids
from math_canonicalizer import math_correct

ROOT = Path(__file__).resolve().parent

CELLS = [
    {"name": "gpt-oss x IMO", "task": "math", "P": 2,
     "prior_signal": "perplexity", "peer_signal": "perplexity",
     "substrate": ROOT / "runs/imobench/gpt-oss-120b/exhaustive_d1_n6",
     "predebate": ROOT / "runs/imobench/gpt-oss-120b/predebate_n6",
     "svr_run":   ROOT / "runs/imobench/gpt-oss-120b/svr_mad_n6_P2_perplexity"},
    {"name": "gpt-oss x HLE", "task": "mc", "P": 2,
     "prior_signal": "perplexity", "peer_signal": "perplexity",
     "substrate": ROOT / "runs/hle/gpt-oss-120b/exhaustive_d1_n6",
     "predebate": ROOT / "runs/hle/gpt-oss-120b/predebate_n6",
     "svr_run":   ROOT / "runs/hle/gpt-oss-120b/svr_mad_n6_P2_perplexity"},
]
QUANTILES = [10, 25, 50, 75, 90, 100]
SIGNALS = ["perplexity", "min_logprob", "confidence"]
N_AGENTS = 6


# ---- Helpers shared with svr_mad.py ----

def rank_agents_by_prior(self_rounds, signal):
    n = len(self_rounds)
    if signal == "perplexity":
        return sorted(range(n), key=lambda i:
                      (self_rounds[i].get("logprob_stats") or {}).get("perplexity") or float("inf"))
    if signal == "min_logprob":
        return sorted(range(n), key=lambda i: -(
            (self_rounds[i].get("logprob_stats") or {}).get("min_logprob") or float("-inf")))
    if signal == "confidence":
        return sorted(range(n), key=lambda i: -(self_rounds[i].get("confidence") or 0))
    raise ValueError(signal)


def rank_cross(answers, self_rounds, n, i, signal):
    own = answers[i]
    cross = [j for j in range(n) if j != i and answers[j] != own]
    if signal == "perplexity":
        return sorted(cross, key=lambda j:
                      (self_rounds[j].get("logprob_stats") or {}).get("perplexity") or float("inf"))
    return sorted(cross, key=lambda j: -(self_rounds[j].get("confidence") or 0))


def _mv(items, prior=None):
    items = [x for x in items if x is not None]
    if not items:
        return prior
    counts = Counter(items)
    top = max(counts.values())
    cands = [a for a, c in counts.items() if c == top]
    if len(cands) == 1:
        return cands[0]
    if prior is not None and prior in cands:
        return prior
    return sorted(cands)[0]


def layered_mv(answers, probes_per_agent, n, canon_fn):
    per_agent = []
    for i in range(n):
        probe_answers = [canon_fn(pr["post_debate_snapshot"])
                         for pr in probes_per_agent.get(i, [])]
        per_agent.append(_mv(probe_answers, prior=answers[i]))
    return _mv(per_agent, prior=_mv(answers))


# ---- Per-signal badness (lower = better, unifies the three signals) ----

def signal_badness(snap_like, signal):
    if signal == "perplexity":
        v = (snap_like.get("logprob_stats") or {}).get("perplexity")
        return None if v is None else float(v)
    if signal == "min_logprob":
        v = (snap_like.get("logprob_stats") or {}).get("min_logprob")
        return None if v is None else -float(v)
    if signal == "confidence":
        v = snap_like.get("confidence")
        return None if v is None else -float(v)
    raise ValueError(signal)


def percentile_thresholds(dist, qs):
    out = {}
    arr = np.asarray(dist)
    for q in qs:
        if q == 100:
            out[q] = float("inf")
        else:
            out[q] = float(np.percentile(arr, q))
    return out


# ---- One-query replay with ablated commit ----

def replay_one(doc, cell, signal_for_commit, T_each):
    """signal_for_commit == "__svr__" -> original SVR-MAD criterion.
    Otherwise: commit iff mean(signal_badness over P probes) <= T_each."""
    n = N_AGENTS
    P = cell["P"]
    task = cell["task"]

    def canon(snap):
        if task == "math":
            return snap.get("parsed_math_answer") or snap.get("boxed_answer")
        return snap.get("boxed_answer")

    self_rounds = [ag["self_round"] for ag in doc["agents"][:n]]
    answers = [canon(sr) for sr in self_rounds]

    probe_by = {}
    for ag in doc["agents"][:n]:
        for pr in ag.get("probes", []):
            probe_by[(ag["agent_id"], pr["peer_id"])] = pr["post_debate_snapshot"]

    iter_order = rank_agents_by_prior(self_rounds, cell["prior_signal"])
    prior_rank = {a: r for r, a in enumerate(iter_order)}
    states = [{"agent_id": i, "prior_rank": prior_rank[i],
               "D": 0, "n_pass": 0,
               "sig_sum": 0.0, "sig_count": 0,
               "peers_used": 0} for i in range(n)]
    planned = {i: rank_cross(answers, self_rounds, n, i, cell["peer_signal"])[:P]
               for i in range(n)}

    cnt = Counter(a for a in answers if a is not None)
    k = len(cnt)
    m = max(cnt.values()) if cnt else 0
    budget = P * (k + m)

    def corr(s):
        if s["D"] > 0:
            return (2 * s["n_pass"] - s["D"]) / s["D"]
        return -s["prior_rank"]

    probes_used = {i: [] for i in range(n)}
    comms = 0
    tokens_probes = 0
    committed = None

    while comms < budget:
        cands = [s for s in states if s["peers_used"] < len(planned[s["agent_id"]])]
        if not cands:
            break
        ar = max(cands, key=corr)
        A = ar["agent_id"]
        plan = planned[A]
        rem = budget - comms
        to_fire = plan[ar["peers_used"]: ar["peers_used"] + min(P, rem)]
        if not to_fire:
            ar["peers_used"] = len(plan)
            continue
        own = answers[A]
        for p in to_fire:
            snap = probe_by.get((A, p))
            if snap is None:
                continue
            probes_used[A].append({"peer_id": p, "post_debate_snapshot": snap})
            ar["D"] += 1
            comms += 1
            tokens_probes += (snap.get("input_tokens") or 0) + (snap.get("output_tokens") or 0)
            if signal_for_commit == "__svr__":
                if canon(snap) == own:
                    ar["n_pass"] += 1
            else:
                sig_bad = signal_badness(snap, signal_for_commit)
                if sig_bad is not None:
                    ar["sig_sum"] += sig_bad
                    ar["sig_count"] += 1
                    # n_pass tracked for the multi-batch corr_score only;
                    # commit predicate below uses MEAN, not n_pass.
                    if T_each == float("inf") or sig_bad <= T_each:
                        ar["n_pass"] += 1
        ar["peers_used"] += len(to_fire)
        # Commit predicate. SVR-MAD: all planned probes' boxed_answers
        # match receiver's own. Ablation: mean post-debate signal across
        # planned probes clears T(q).
        if ar["D"] == len(plan) and ar["D"] > 0:
            if signal_for_commit == "__svr__":
                if ar["n_pass"] == ar["D"]:
                    committed = A
                    break
            else:
                if ar["sig_count"] > 0:
                    mean_sig = ar["sig_sum"] / ar["sig_count"]
                    if T_each == float("inf") or mean_sig <= T_each:
                        committed = A
                        break

    if committed is not None:
        final = answers[committed]
        fallback = False
    else:
        final = layered_mv(answers, probes_used, n, canon)
        fallback = True

    gt_raw = doc.get("ground_truth_answer")
    if task == "math":
        correct = bool(math_correct(final, gt_raw)) if final is not None else False
    else:
        correct = final is not None and str(final).strip() == str(gt_raw).strip()

    tokens_pre = sum((sr.get("input_tokens") or 0) + (sr.get("output_tokens") or 0)
                     for sr in self_rounds)
    return {
        "correct": correct,
        "comms": comms,
        "tokens": tokens_pre + tokens_probes,
        "committed": committed is not None,
        "fallback": fallback,
    }


def summarize(results, *, cell, method, signal, quantile=None, T_each=None):
    n = len(results)
    if n == 0:
        return None
    n_correct = sum(1 for r in results if r["correct"])
    n_committed = sum(1 for r in results if r["committed"])
    n_fallback = sum(1 for r in results if r["fallback"])
    sum_comms = sum(r["comms"] for r in results)
    sum_tokens = sum(r["tokens"] for r in results)
    return {
        "cell": cell["name"], "method": method, "signal": signal,
        "quantile": quantile, "T_each": T_each,
        "acc": n_correct / n,
        "comms_per_q": sum_comms / n,
        "tokens_per_q_K": sum_tokens / n / 1000,
        "n_committed": n_committed,
        "n_fallback": n_fallback,
        "n_total": n,
    }


def signal_distribution(docs, signal):
    vals = []
    for doc in docs:
        for ag in doc["agents"][:N_AGENTS]:
            sr = ag.get("self_round") or {}
            b = signal_badness(sr, signal)
            if b is not None:
                vals.append(b)
    return vals


def evaluate_svr_mad_live(cell, subset):
    """Headline SVR-MAD numbers: read live runs + predebates with the same
    accounting as SVR-MAD/evaluate_runs.py::evaluate_svr_mad."""
    task = cell["task"]
    n_correct = n = sum_tok = sum_comm = 0
    for qid in sorted(subset):
        pre_f = cell["predebate"] / f"{qid}.json"
        svr_f = cell["svr_run"] / f"{qid}.json"
        if not (pre_f.exists() and svr_f.exists()):
            continue
        pre = json.loads(pre_f.read_text())
        doc = json.loads(svr_f.read_text())
        n += 1
        for ag in pre["agents"]:
            sr = ag.get("self_round") or {}
            sum_tok += (sr.get("input_tokens") or 0) + (sr.get("output_tokens") or 0)
        sum_tok += (doc.get("total_input_tokens") or 0) + (doc.get("total_output_tokens") or 0)
        sum_comm += int(doc.get("comms_used") or 0)
        pred = doc.get("final_answer")
        gt = doc.get("ground_truth_answer")
        if pred is None:
            continue
        if task == "math":
            if math_correct(pred, gt):
                n_correct += 1
        else:
            if str(pred).strip() == str(gt).strip():
                n_correct += 1
    if n == 0:
        return None
    return {
        "cell": cell["name"], "method": "svr_mad", "signal": "__svr__",
        "quantile": None, "T_each": None,
        "acc": n_correct / n,
        "comms_per_q": sum_comm / n,
        "tokens_per_q_K": sum_tok / n / 1000,
        "n_committed": None, "n_fallback": None, "n_total": n,
    }


def run_cell(cell):
    subset = non_unanimous_qids(cell["predebate"], cell["task"])
    docs = []
    for qid in sorted(subset):
        f = cell["substrate"] / f"{qid}.json"
        if f.exists():
            docs.append(json.loads(f.read_text()))
    print(f"\n=== {cell['name']} (n={len(docs)}, P={cell['P']}, "
          f"prior={cell['prior_signal']}) ===")

    rows = []
    svr_row = evaluate_svr_mad_live(cell, subset)
    rows.append(svr_row)
    print(f"SVR-MAD (live): acc={svr_row['acc']*100:.2f}% "
          f"comms/q={svr_row['comms_per_q']:.2f} "
          f"tokens/q={svr_row['tokens_per_q_K']:.2f}K "
          f"n={svr_row['n_total']}")

    for signal in SIGNALS:
        dist = signal_distribution(docs, signal)
        if not dist:
            print(f"  {signal}: no values, skipping")
            continue
        ts = percentile_thresholds(dist, QUANTILES)
        for q in QUANTILES:
            T = ts[q]
            results = [replay_one(doc, cell, signal, T) for doc in docs]
            row = summarize(results, cell=cell, method="ablation",
                            signal=signal, quantile=q, T_each=T)
            rows.append(row)
            T_str = "+inf" if T == float("inf") else f"{T:.3f}"
            print(f"  {signal:11s} q={q:>3d} T={T_str:>10s}: "
                  f"acc={row['acc']*100:6.2f}% "
                  f"comms/q={row['comms_per_q']:5.2f} "
                  f"tokens/q={row['tokens_per_q_K']:6.2f}K "
                  f"commit={row['n_committed']:>4d} fb={row['n_fallback']:>4d}")
    return rows


def matched_table(all_rows):
    by_cell = {}
    for r in all_rows:
        by_cell.setdefault(r["cell"], []).append(r)
    print("\n" + "=" * 110)
    print("MATCHED-TOKEN-COST TABLE")
    print("=" * 110)
    print(f"{'Cell':<18} {'SVR-MAD':<18}"
          f" {'perp (best)':<28} {'min_logprob (best)':<28} {'confidence (best)':<28}")
    print("-" * 110)
    for cell_name, rows in by_cell.items():
        svr = next(r for r in rows if r["method"] == "svr_mad")
        svr_cell = f"{svr['acc']*100:.2f}% / {svr['tokens_per_q_K']:.1f}K"
        line = f"{cell_name:<18} {svr_cell:<18}"
        for sig in SIGNALS:
            cands = [r for r in rows
                     if r["method"] == "ablation" and r["signal"] == sig
                     and r["tokens_per_q_K"] <= svr["tokens_per_q_K"] + 1e-9]
            if not cands:
                line += f" {'-':<28}"
            else:
                best = max(cands, key=lambda r: (r["acc"], -r["tokens_per_q_K"]))
                cell_str = (f"q={best['quantile']} "
                            f"{best['acc']*100:.2f}% / "
                            f"{best['tokens_per_q_K']:.1f}K")
                line += f" {cell_str:<28}"
        print(line)
    print("=" * 110)


def interpretation(all_rows):
    by_cell = {}
    for r in all_rows:
        by_cell.setdefault(r["cell"], []).append(r)
    print("\nINTERPRETATION")
    print("-" * 110)
    for cell_name, rows in by_cell.items():
        svr = next(r for r in rows if r["method"] == "svr_mad")
        cands = [r for r in rows
                 if r["method"] == "ablation"
                 and r["tokens_per_q_K"] <= svr["tokens_per_q_K"] + 1e-9]
        if not cands:
            print(f"{cell_name}: no within-budget ablation point")
            continue
        best = max(cands, key=lambda r: (r["acc"], -r["tokens_per_q_K"]))
        gap = (svr["acc"] - best["acc"]) * 100
        verdict = "SVR signal wins" if gap > 1.0 else (
            "tie (control flow does the work)" if gap < 0.5 else "narrow win"
        )
        print(f"{cell_name:<18}  SVR={svr['acc']*100:.2f}%  "
              f"best ablation={best['signal']}@q={best['quantile']} "
              f"{best['acc']*100:.2f}%  "
              f"gap={gap:+.2f}pp  -> {verdict}")


def plot_ablation(all_rows, out_dir):
    by_cell = {}
    for r in all_rows:
        by_cell.setdefault(r["cell"], []).append(r)

    PANEL_CELLS = [
        ("gpt-oss x IMO", "GPT-OSS-120B  x  IMO"),
        ("gpt-oss x HLE", "GPT-OSS-120B  x  HLE"),
    ]
    PRIOR_STYLES = [
        ("min_logprob", "min-LL", "o", "C0", "--"),
        ("perplexity",  "PPL",    "s", "C1", "--"),
        ("confidence",  "conf",   "^", "C2", "--"),
    ]
    SVR_STYLE = ("D", "C3", "-", "SVR")

    fig, axs = plt.subplots(nrows=1, ncols=len(PANEL_CELLS), figsize=(5.5, 3),
                            sharey=False)
    for ax, (cell_name, title) in zip(axs, PANEL_CELLS):
        rows = by_cell.get(cell_name, [])
        svr = next((r for r in rows if r["method"] == "svr_mad"), None)
        for sig_key, label, marker, color, ls in PRIOR_STYLES:
            pts = sorted([r for r in rows
                          if r["method"] == "ablation" and r["signal"] == sig_key],
                         key=lambda r: r["tokens_per_q_K"])
            xs = [r["tokens_per_q_K"] for r in pts]
            ys = [r["acc"] * 100 for r in pts]
            ax.plot(xs, ys, marker=marker, linestyle=ls, color=color,
                    markersize=4, markerfacecolor="white",
                    markeredgecolor=color, markeredgewidth=1.2, label=label)
        if svr is not None:
            marker, color, ls, label = SVR_STYLE
            ax.plot([svr["tokens_per_q_K"]], [svr["acc"] * 100],
                    marker=marker, markersize=7, color=color,
                    markerfacecolor=color, markeredgecolor=color,
                    markeredgewidth=1.2, linestyle="None", label=label)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Tok ($\\times 10^{3}$) / question", fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.7)
        ax.tick_params(axis="y", which="major", labelsize=11)
        ax.tick_params(axis="x", which="major", labelsize=11)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axs[0].set_ylabel("Accuracy (%)", fontsize=12)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.tight_layout(rect=[0, 0, 1, 1], w_pad=1.2)
    fig.legend(handles, labels, loc="upper center",
               bbox_to_anchor=(0.55, 1.08), ncol=4, fontsize=12, frameon=False,
               borderpad=0, columnspacing=1.0, handletextpad=0.3)

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out = out_dir / f"ablation.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.02)
        print(f"\nsaved {out}")


def main():
    all_rows = []
    for cell in CELLS:
        all_rows.extend(run_cell(cell))
    matched_table(all_rows)
    interpretation(all_rows)
    plot_ablation(all_rows, ROOT / "figures")


if __name__ == "__main__":
    main()
