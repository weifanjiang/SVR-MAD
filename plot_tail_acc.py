"""Tail accuracy plot: per-method correct counts on the tail subset
K in {1, 2, 3} (K = #round-0-correct agents). Output:
figures/tail-acc.{pdf,png}."""
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from data_loader import non_unanimous_qids
from math_canonicalizer import math_correct

ROOT = Path(__file__).parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

AGREEMENT_THRESHOLD = 5
K_TAIL = {1, 2, 3}
SID_SKIP_RATE = {  # per-cell SID-ET skip rate; matches evaluate_runs.py tuning
    "gpt-oss-120b x IMO":  60,
    "gpt-oss-120b x HLE":  70,
    "deepseek-v3.1 x IMO": 50,
    "deepseek-v3.1 x HLE": 60,
}

SETTINGS = [
    {"key": "gpt-oss-120b x IMO",  "dataset": "IMO", "task": "math",
     "runs_dir": ROOT / "runs/imobench/gpt-oss-120b",
     "svr_subdir": "svr_mad_n6_P2_perplexity"},
    {"key": "gpt-oss-120b x HLE",  "dataset": "HLE", "task": "mc",
     "runs_dir": ROOT / "runs/hle/gpt-oss-120b",
     "svr_subdir": "svr_mad_n6_P2_perplexity"},
    {"key": "deepseek-v3.1 x IMO", "dataset": "IMO", "task": "math",
     "runs_dir": ROOT / "runs/imobench/deepseek-v3.1",
     "svr_subdir": "svr_mad_n6_P3_min_logprob"},
    {"key": "deepseek-v3.1 x HLE", "dataset": "HLE", "task": "mc",
     "runs_dir": ROOT / "runs/hle/deepseek-v3.1",
     "svr_subdir": "svr_mad_n6_P3_min_logprob"},
]

METHODS = ["Self-Cons.", "GroupDebate", "SID", "S2-MAD", "SVR-MAD"]


# ---------- helpers ----------

def snap_answer(snap, task):
    if task == "math":
        return snap.get("parsed_math_answer") or snap.get("boxed_answer")
    return snap.get("boxed_answer")


def gold_for(doc, task):
    if task == "math":
        return doc.get("parsed_ground_truth_answer") or doc.get("ground_truth_answer")
    return doc.get("ground_truth_answer")


def _mv_pick(items, prior=None):
    safe = [a for a in items if a is not None]
    if not safe:
        return None, 0
    c = Counter(safe)
    top = max(c.values())
    tied = [a for a, cnt in c.items() if cnt == top]
    if len(tied) == 1:
        return tied[0], top
    if prior is not None and prior in tied:
        return prior, top
    return sorted(tied)[0], top


def round0_mv_canonical(predebate, task):
    answers = [snap_answer(ag["self_round"], task) for ag in predebate["agents"]]
    winner, _ = _mv_pick(answers)
    return winner


def _eval_2round_es_correct(r1_ans, r2_ans, gold, prior):
    w1, c1 = _mv_pick(r1_ans, prior=prior)
    if c1 >= AGREEMENT_THRESHOLD:
        return w1 is not None and w1 == gold
    w2, _ = _mv_pick(r2_ans, prior=prior)
    return w2 is not None and w2 == gold


def load_runs(dirpath, subset):
    out = {}
    if not dirpath.exists():
        return out
    for qid in sorted(subset):
        f = dirpath / f"{qid}.json"
        if f.exists():
            out[qid] = json.loads(f.read_text())
    return out


def K_of(predebate_doc, task):
    """Count agents whose round-0 answer is correct (math_correct for math,
    string equality for MC)."""
    gold = predebate_doc.get("ground_truth_answer")
    k = 0
    for ag in predebate_doc["agents"]:
        ans = (ag.get("self_round") or {}).get("boxed_answer")
        if ans is None:
            continue
        if task == "math":
            if math_correct(ans, gold):
                k += 1
        else:
            if str(ans).strip() == str(gold).strip():
                k += 1
    return k


# ---------- per-query correctness ----------

def per_query_self_cons(predebates, task):
    out = {}
    for qid, d in predebates.items():
        gold = gold_for(d, task)
        answers = [snap_answer(ag["self_round"], task) for ag in d["agents"]]
        winner, _ = _mv_pick(answers)
        out[qid] = winner is not None and winner == gold
    return out


def per_query_s2mad(predebates, runs, task):
    out = {}
    for qid, doc in runs.items():
        pre = predebates.get(qid)
        if pre is None:
            continue
        gold = gold_for(doc, task)
        prior = round0_mv_canonical(pre, task)
        r1 = [snap_answer(ag["rounds"][0]["post_debate_snapshot"], task) for ag in doc["agents"]]
        r2 = [snap_answer(ag["rounds"][1]["post_debate_snapshot"], task) for ag in doc["agents"]]
        out[qid] = _eval_2round_es_correct(r1, r2, gold, prior)
    return out


def per_query_groupdebate(predebates, runs, task):
    out = {}
    for qid, doc in runs.items():
        pre = predebates.get(qid)
        if pre is None:
            continue
        gold = gold_for(doc, task)
        prior = round0_mv_canonical(pre, task)
        r1 = [snap_answer(ag["rounds"][0]["post_debate_snapshot"], task) for ag in doc["agents"]]
        r2 = [snap_answer(ag["rounds"][1]["post_debate_snapshot"], task) for ag in doc["agents"]]
        out[qid] = _eval_2round_es_correct(r1, r2, gold, prior)
    return out


def per_query_sid_et(predebates, sid_runs, task, skip_rate):
    def perp(qid):
        sr = predebates[qid]["agents"][0]["self_round"]
        return (sr.get("logprob_stats") or {}).get("perplexity") or float("inf")
    qids = list(predebates.keys())
    qids_sorted = sorted(qids, key=perp)
    n_skip = int(round(skip_rate / 100.0 * len(qids_sorted)))
    skipped = set(qids_sorted[:n_skip])
    out = {}
    for qid, pre in predebates.items():
        gold = gold_for(pre, task)
        prior = round0_mv_canonical(pre, task)
        if qid in skipped:
            answers = [snap_answer(ag["self_round"], task) for ag in pre["agents"]]
            winner, _ = _mv_pick(answers)
            out[qid] = winner is not None and winner == gold
        else:
            sid = sid_runs.get(qid)
            if sid is None:
                continue
            r1 = [snap_answer(ag["rounds"][0]["post_debate_snapshot"], task) for ag in sid["agents"]]
            r2 = [snap_answer(ag["rounds"][1]["post_debate_snapshot"], task) for ag in sid["agents"]]
            out[qid] = _eval_2round_es_correct(r1, r2, gold, prior)
    return out


def per_query_svr_mad(svr_runs, task):
    out = {}
    for qid, doc in svr_runs.items():
        gold = doc.get("ground_truth_answer")
        pred = doc.get("final_answer")
        if pred is None:
            out[qid] = False
        elif task == "math":
            out[qid] = bool(math_correct(pred, gold))
        else:
            out[qid] = str(pred).strip() == str(gold).strip()
    return out


# ---------- driver ----------

def main():
    correct_counts = {}    # (setting_key, method) -> int
    tail_n = {}            # setting_key -> int (# qids in K_TAIL)

    for s in SETTINGS:
        subset = non_unanimous_qids(s["runs_dir"] / "predebate_n6", s["task"])
        runs_dir = s["runs_dir"]
        task = s["task"]
        predebates = load_runs(runs_dir / "predebate_n6", subset)
        sid_runs = load_runs(runs_dir / "sid_a2a_n6d2", subset)
        s2_runs = load_runs(runs_dir / "s2mad_n6d2", subset)
        gd_runs = load_runs(runs_dir / "groupdebate_n6d2", subset)
        svr_runs = load_runs(runs_dir / s["svr_subdir"], subset)

        K = {qid: K_of(predebates[qid], task) for qid in predebates}
        tail_qids = {qid for qid in predebates if K[qid] in K_TAIL}
        tail_n[s["key"]] = len(tail_qids)

        pq = {
            "Self-Cons.":  per_query_self_cons(predebates, task),
            "GroupDebate": per_query_groupdebate(predebates, gd_runs, task),
            "SID":         per_query_sid_et(predebates, sid_runs, task, SID_SKIP_RATE[s["key"]]),
            "S2-MAD":      per_query_s2mad(predebates, s2_runs, task),
            "SVR-MAD":     per_query_svr_mad(svr_runs, task),
        }
        for method in METHODS:
            correct_counts[(s["key"], method)] = sum(1 for q in tail_qids if pq[method].get(q))
        print(f"{s['key']:<25}  tail n = {tail_n[s['key']]:<4}  "
              + "  ".join(f"{m}={correct_counts[(s['key'], m)]}" for m in METHODS))

    # ---------- plot ----------

    METHOD_STYLES = [
        ("Self-Cons.",  "#cccccc", ""),
        ("GroupDebate", "#7fb3d5", "\\\\"),
        ("SID",         "#f5b041", "+"),
        ("S2-MAD",      "#a569bd", "x"),
        ("SVR-MAD",     "#e74c3c", "//"),
    ]
    METHOD_LABELS = {
        "Self-Cons.":  "Self Con.",
        "GroupDebate": "GroupDebate",
        "SID":         "SID-ET",
        "S2-MAD":      r"S$^2$-MAD",
        "SVR-MAD":     "SVR-MAD",
    }
    SETTING_LABELS = {
        "gpt-oss-120b x IMO":  "GPT-OSS-120B\n" + r"$\times$ IMO",
        "gpt-oss-120b x HLE":  "GPT-OSS-120B\n" + r"$\times$ HLE",
        "deepseek-v3.1 x IMO": "DeepSeek-V3.1\n" + r"$\times$ IMO",
        "deepseek-v3.1 x HLE": "DeepSeek-V3.1\n" + r"$\times$ HLE",
    }
    SETTING_ORDER = [s["key"] for s in SETTINGS]

    x = np.arange(len(SETTING_ORDER))
    n_methods = len(METHOD_STYLES)
    width = 0.85 / n_methods

    fig, ax = plt.subplots(figsize=(7.5, 2.5))
    max_val = 0
    for i, (method, color, hatch) in enumerate(METHOD_STYLES):
        offset = (i - (n_methods - 1) / 2) * width
        vals = [correct_counts[(s, method)] for s in SETTING_ORDER]
        max_val = max(max_val, max(vals))
        ax.bar(x + offset, vals, width, label=METHOD_LABELS[method], color=color,
               alpha=0.9, hatch=hatch, edgecolor="black", linewidth=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels([SETTING_LABELS[s] for s in SETTING_ORDER], fontsize=10)
    ax.set_ylim(0, max_val + 5)
    ax.set_ylabel("# Correct on Hard Problems", fontsize=12)
    ax.tick_params(axis="y", labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle="--", alpha=0.7)
    ax.legend(loc="upper center", ncol=5, fontsize=11, frameon=False,
              bbox_to_anchor=(0.48, 1.18), columnspacing=1.2, handletextpad=0.5)

    for ext in ("pdf", "png"):
        out = FIG_DIR / f"tail-acc.{ext}"
        plt.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.02)
        print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
