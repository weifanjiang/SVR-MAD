"""Sensitivity of SVR-MAD to the sender-ranking criterion. Replays each setting
over the exhaustive d=1 substrate ranking senders by the initial correctness
score (the shipped behavior) and by the live correctness score, and reports the
shift in accuracy (with a paired McNemar test) and communication cost.
Output: stdout table."""
import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_loader import non_unanimous_qids
from math_canonicalizer import math_correct
from significance import mcnemar

ROOT = Path(__file__).resolve().parent
SETTINGS = [
    ("GPT-OSS-120B", "IMO", "math", ROOT / "runs/imobench/gpt-oss-120b", "perplexity", 2, 2),
    ("GPT-OSS-120B", "HLE", "mc", ROOT / "runs/hle/gpt-oss-120b", "perplexity", 2, 2),
    ("DeepSeek-V3.1", "IMO", "math", ROOT / "runs/imobench/deepseek-v3.1", "min_logprob", 3, 3),
    ("DeepSeek-V3.1", "HLE", "mc", ROOT / "runs/hle/deepseek-v3.1", "min_logprob", 3, 3),
]


@lru_cache(maxsize=None)
def _eq_math(a, b):
    return bool(math_correct(a, b))


def badness(sr, sig):
    ls = sr.get("logprob_stats") or {}
    if sig == "perplexity":
        return ls.get("perplexity") or float("inf")
    if sig == "min_logprob":
        return -(ls.get("min_logprob") or float("-inf"))
    return -(sr.get("confidence") or 0)


def answer(snap, task):
    return snap.get("parsed_math_answer") if task == "math" else snap.get("boxed_answer")


def mv(items, prior=None):
    items = [x for x in items if x is not None]
    if not items:
        return prior
    cnt = Counter(items)
    top = max(cnt.values())
    tied = [a for a, c in cnt.items() if c == top]
    if len(tied) == 1:
        return tied[0]
    if prior is not None and prior in tied:
        return prior
    return sorted(tied)[0]


def replay(pre, exh, task, S, C, prior_sig, peer_sig, peer_mode):
    """peer_mode: 'signal' (raw peer signal), 'init' (initial score), 'live' (live score)."""
    sr = [a["self_round"] for a in pre["agents"]]
    n = len(sr)
    ans = [answer(x, task) for x in sr]
    eq = ((lambda a, b: a is not None and b is not None and _eq_math(a, b)) if task == "math"
          else (lambda a, b: a is not None and b is not None and a == b))
    probe = {(a["agent_id"], p["peer_id"]): p["post_debate_snapshot"]
             for a in exh["agents"] for p in a.get("probes", [])}
    rank = {a: r for r, a in enumerate(sorted(range(n), key=lambda i: badness(sr[i], prior_sig)))}
    st = {i: dict(D=0, retain=0, flip=0, deb=set()) for i in range(n)}
    disagree = {i: ([j for j in range(n) if j != i and ans[j] is not None and ans[j] != ans[i]]
                    if ans[i] is not None else []) for i in range(n)}
    cnt = Counter(a for a in ans if a is not None)
    budget = S * (len(cnt) + (max(cnt.values()) if cnt else 0))

    def corr(i):
        s = st[i]
        return (s["retain"] - s["flip"]) / s["D"] if s["D"] else -rank[i]

    obs = {i: [] for i in range(n)}
    comms = tok = 0
    committed = None
    while comms < budget:
        cand = [i for i in range(n)
                if st[i]["flip"] == 0 and any(j not in st[i]["deb"] for j in disagree[i])]
        if not cand:
            break
        A = max(cand, key=corr)
        rest = [j for j in disagree[A] if j not in st[A]["deb"]]
        if peer_mode == "signal":
            rest.sort(key=lambda j: badness(sr[j], peer_sig))
        elif peer_mode == "init":
            rest.sort(key=lambda j: rank[j])
        else:
            rest.sort(key=lambda j: -corr(j))
        fire = rest[: min(S, budget - comms)]
        if not fire:
            st[A]["deb"].update(disagree[A])
            continue
        for p in fire:
            comms += 1
            st[A]["deb"].add(p)
            snap = probe.get((A, p))
            if snap is None:
                continue
            tok += (snap.get("input_tokens") or 0) + (snap.get("output_tokens") or 0)
            pa = answer(snap, task)
            if pa is None:
                continue
            obs[A].append(pa)
            st[A]["D"] += 1
            if eq(pa, ans[A]):
                st[A]["retain"] += 1
            else:
                st[A]["flip"] += 1
        req = min(C, len(disagree[A]))
        unread = len(st[A]["deb"]) - st[A]["D"]
        if unread > 0:
            req -= unread
        if len(st[A]["deb"]) >= req and corr(A) >= 1:
            committed = A
            break
    final = ans[committed] if committed is not None else mv(
        [mv(obs[i], prior=ans[i]) if obs[i] else ans[i] for i in range(n) if ans[i] is not None],
        prior=mv([a for a in ans if a is not None]))
    gold = pre["ground_truth_answer"]
    ok = final is not None and (_eq_math(final, gold) if task == "math"
                                else str(final).strip() == str(gold).strip())
    tok += sum((x.get("input_tokens") or 0) + (x.get("output_tokens") or 0) for x in sr)
    return bool(ok), comms, tok


def main():
    for llm, ds, task, rd, sig, S, C in SETTINGS:
        res = {m: {} for m in ["signal", "init", "live"]}
        for qid in sorted(non_unanimous_qids(rd / "predebate_n6", task)):
            pf = rd / "predebate_n6" / ("%s.json" % qid)
            ef = rd / "exhaustive_d1_n6" / ("%s.json" % qid)
            if not (pf.exists() and ef.exists()):
                continue
            pre = json.loads(pf.read_text())
            exh = json.loads(ef.read_text())
            for m in res:
                res[m][qid] = replay(pre, exh, task, S, C, sig, sig, m)
        qids = sorted(res["signal"])
        assert all(res["signal"][q] == res["init"][q] for q in qids), \
            "initial-score ordering diverged from the shipped signal ordering"
        base = np.array([float(res["init"][q][0]) for q in qids])
        live = np.array([float(res["live"][q][0]) for q in qids])
        win, loss, p = mcnemar(live, base)
        agg = lambda m, k: sum(v[k] for v in res[m].values()) / len(qids)
        print("%-13s / %-3s  n=%3d   dacc=%+.2f pp  win=%d loss=%d  p=%.3f   "
              "dNComm=%+.1f%%  dTok=%+.1f%%"
              % (llm, ds, len(qids), 100 * (live.mean() - base.mean()), win, loss, p,
                 100 * (agg("live", 1) - agg("init", 1)) / agg("init", 1),
                 100 * (agg("live", 2) - agg("init", 2)) / agg("init", 2)))


if __name__ == "__main__":
    main()
