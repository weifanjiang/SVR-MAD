"""Statistical uncertainty for the main evaluation: paired McNemar tests and
10,000-sample paired bootstrap CIs on the accuracy difference, per setting and
pooled. Every interval re-seeds, so results do not depend on evaluation order.
Output: stdout table."""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_runs as ev
from data_loader import non_unanimous_qids
from math_canonicalizer import math_correct

NBOOT = 10000
SEED = 0


def pq_self_consistency(pre, task):
    out = {}
    for qid, d in pre.items():
        w, _ = ev._mv_pick([ev.snap_answer(ag["self_round"], task) for ag in d["agents"]])
        out[qid] = bool(w is not None and w == ev.gold_for(d, task))
    return out


def _two_round(doc, pre, task, r1, r2, r1i, r1o, r2i, r2o, c1, c2):
    correct, *_ = ev._eval_2round_es(r1, r2, r1i, r1o, r2i, r2o, c1, c2,
                                     ev.gold_for(doc, task),
                                     ev.round0_mv_canonical(pre, task))
    return bool(correct)


def _round_answers(agents, r, task):
    return [ev.snap_answer(ag["rounds"][r]["post_debate_snapshot"], task) for ag in agents]


def pq_s2mad(pre, runs, task):
    out = {}
    for qid, doc in runs.items():
        p = pre.get(qid)
        if p is None:
            continue
        A = doc["agents"]
        g = lambda r, k: sum((ag["rounds"][r].get("post_debate_snapshot") or {}).get(k) or 0 for ag in A)
        c = lambda r: sum(len(ag["rounds"][r].get("peers_received_from") or []) for ag in A)
        out[qid] = _two_round(doc, p, task, _round_answers(A, 0, task), _round_answers(A, 1, task),
                              g(0, "input_tokens"), g(0, "output_tokens"),
                              g(1, "input_tokens"), g(1, "output_tokens"), c(0), c(1))
    return out


def pq_groupdebate(pre, runs, task):
    out = {}
    for qid, doc in runs.items():
        p = pre.get(qid)
        if p is None:
            continue
        A = doc["agents"]
        ts = lambda r, key, kind: sum((ag["rounds"][r].get(key) or {}).get(kind) or 0 for ag in A)
        cm = ev._gd_intra_inter_comms(doc)
        out[qid] = _two_round(
            doc, p, task, _round_answers(A, 0, task), _round_answers(A, 1, task),
            ts(0, "intra_group_snapshot", "input_tokens") + ts(0, "post_debate_snapshot", "input_tokens"),
            ts(0, "intra_group_snapshot", "output_tokens") + ts(0, "post_debate_snapshot", "output_tokens"),
            ts(1, "intra_group_snapshot", "input_tokens") + ts(1, "post_debate_snapshot", "input_tokens"),
            ts(1, "intra_group_snapshot", "output_tokens") + ts(1, "post_debate_snapshot", "output_tokens"),
            cm[0], cm[1])
    return out


def pq_sid(pre, runs, task, skip_rate):
    def perp(qid):
        sr0 = pre[qid]["agents"][0]["self_round"]
        return (sr0.get("logprob_stats") or {}).get("perplexity") or float("inf")
    order = sorted(pre.keys(), key=perp)
    skipped = set(order[:int(round(skip_rate / 100.0 * len(order)))])
    out = {}
    for qid, p in pre.items():
        gold = ev.gold_for(p, task)
        if qid in skipped:
            w, _ = ev._mv_pick([ev.snap_answer(ag["self_round"], task) for ag in p["agents"]])
            out[qid] = bool(w is not None and w == gold)
            continue
        doc = runs.get(qid)
        if doc is None:
            continue
        A = doc["agents"]
        g = lambda r, k: sum((ag["rounds"][r].get("post_debate_snapshot") or {}).get(k) or 0 for ag in A)
        rc = len(p["agents"]) * (len(p["agents"]) - 1)
        out[qid] = _two_round(doc, p, task, _round_answers(A, 0, task), _round_answers(A, 1, task),
                              g(0, "input_tokens"), g(0, "output_tokens"),
                              g(1, "input_tokens"), g(1, "output_tokens"), rc, rc)
    return out


def pq_svr(pre, runs, task):
    out = {}
    for qid, doc in runs.items():
        if qid not in pre:
            continue
        pred, gt = doc.get("final_answer"), doc.get("ground_truth_answer")
        if pred is None:
            ok = False
        elif task == "math":
            ok = bool(math_correct(pred, gt))
        else:
            ok = str(pred).strip() == str(gt).strip()
        out[qid] = ok
    return out


def mcnemar(sv, bs):
    b = int(((sv == 1) & (bs == 0)).sum())
    c = int(((sv == 0) & (bs == 1)).sum())
    p = binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue if b + c else 1.0
    return b, c, p


def boot_ci(sv, bs):
    """Fresh generator per interval: the CI is a function of the data alone."""
    rng = np.random.default_rng(SEED)
    d = sv - bs
    n = len(d)
    draws = np.array([d[rng.integers(0, n, n)].mean() for _ in range(NBOOT)])
    return np.percentile(draws, [2.5, 97.5]) * 100


def report(name, sv, bs):
    b, c, p = mcnemar(sv, bs)
    lo, hi = boot_ci(sv, bs)
    print("  vs %-17s dacc=%+5.2f  CI95=[%+6.2f,%+6.2f]  b=%3d c=%3d  p=%.4g"
          % (name, 100 * (sv - bs).mean(), lo, hi, b, c, p))


def main():
    pooled = {}
    for s in ev.SETTINGS:
        rd, task = s["runs_dir"], s["task"]
        subset = non_unanimous_qids(rd / "predebate_n6", task)
        pre = ev.load_runs(rd / "predebate_n6", subset)
        gd_runs = ev.load_runs(rd / "groupdebate_n6d2", subset)
        s2_runs = ev.load_runs(rd / "s2mad_n6d2", subset)
        sid_runs = ev.load_runs(rd / "sid_a2a_n6d2", subset)
        svr_runs = ev.load_runs(rd / s["svr_mad_subdir"], subset)

        svr_agg = ev.evaluate_svr_mad(pre, svr_runs, task)
        sid_agg = ev.evaluate_sid_with_tuning(pre, sid_runs, task, svr_agg["tok_k"], svr_agg["acc"])
        methods = {"Self Consistency": (pq_self_consistency(pre, task),
                                        ev.evaluate_self_consistency(pre, task)),
                   "GroupDebate": (pq_groupdebate(pre, gd_runs, task),
                                   ev.evaluate_groupdebate(pre, gd_runs, task)),
                   "SID-ET": (pq_sid(pre, sid_runs, task, sid_agg["skip_rate"]), sid_agg),
                   "S2-MAD": (pq_s2mad(pre, s2_runs, task), ev.evaluate_s2mad(pre, s2_runs, task)),
                   "SVR-MAD": (pq_svr(pre, svr_runs, task), svr_agg)}
        for name, (pq, agg) in methods.items():
            got = np.mean([pq[q] for q in pq])
            assert abs(got - agg["acc"]) < 1e-9, "%s: per-question %r != aggregate %r" % (name, got, agg["acc"])

        svr_pq = methods["SVR-MAD"][0]
        qids = sorted(svr_pq)
        sv = np.array([float(svr_pq[q]) for q in qids])
        print("%s / %s   n=%d  (SID-ET skip %d%%)" % (s["llm"], s["dataset"], len(qids), sid_agg["skip_rate"]))
        for name, (pq, _) in methods.items():
            if name == "SVR-MAD":
                continue
            bs = np.array([float(pq[q]) for q in qids])
            report(name, sv, bs)
            pooled.setdefault(name, ([], []))[0].append(sv)
            pooled[name][1].append(bs)
        print()

    print("POOLED   n=%d" % sum(len(v) for v in pooled["GroupDebate"][0]))
    for name, (svs, bss) in pooled.items():
        report(name, np.concatenate(svs), np.concatenate(bss))


if __name__ == "__main__":
    main()
