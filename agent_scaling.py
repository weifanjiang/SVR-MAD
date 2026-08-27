"""Communication cost as the number of agents grows. Replays SVR-MAD over the
first N agents of each question, N = 3..6, using the acceptance rule that
produced the main results. Output: stdout table."""
import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_loader import non_unanimous_qids
from math_canonicalizer import math_correct

N_GRID = [3, 4, 5, 6]
ROOT = Path(__file__).resolve().parent
SETTINGS = [
    ("GPT-OSS/IMO", ROOT / "runs/imobench/gpt-oss-120b", "math", 2, "perplexity"),
    ("GPT-OSS/HLE", ROOT / "runs/hle/gpt-oss-120b", "mc", 2, "perplexity"),
    ("DeepSeek/IMO", ROOT / "runs/imobench/deepseek-v3.1", "math", 3, "min_logprob"),
    ("DeepSeek/HLE", ROOT / "runs/hle/deepseek-v3.1", "mc", 3, "min_logprob"),
]


@lru_cache(maxsize=None)
def _meq(a, b):
    return bool(math_correct(a, b))


def badness(sr, signal):
    ls = sr.get("logprob_stats") or {}
    if signal == "perplexity":
        return ls.get("perplexity") or float("inf")
    if signal == "min_logprob":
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


def replay(sr, probe, ans, task, S, signal, n):
    eq = ((lambda a, b: a is not None and b is not None and _meq(a, b)) if task == "math"
          else (lambda a, b: a is not None and b is not None and a == b))
    rank = {a: r for r, a in enumerate(sorted(range(n), key=lambda i: badness(sr[i], signal)))}
    st = {i: dict(D=0, retain=0, flip=0, used=0) for i in range(n)}
    plan = {i: (sorted([j for j in range(n) if j != i and ans[j] is not None and ans[j] != ans[i]],
                       key=lambda j: badness(sr[j], signal))[:S] if ans[i] is not None else [])
            for i in range(n)}
    cnt = Counter(a for a in ans if a is not None)
    budget = S * (len(cnt) + (max(cnt.values()) if cnt else 0))

    def corr(i):
        s = st[i]
        return (s["retain"] - s["flip"]) / s["D"] if s["D"] else -rank[i]

    obs = {i: [] for i in range(n)}
    comms = 0
    committed = None
    while comms < budget:
        cand = [i for i in range(n) if st[i]["used"] < len(plan[i])]
        if not cand:
            break
        r = max(cand, key=corr)
        fire = plan[r][st[r]["used"]: st[r]["used"] + min(S, budget - comms)]
        if not fire:
            st[r]["used"] = len(plan[r])
            continue
        for p in fire:
            comms += 1
            st[r]["used"] += 1
            snap = probe.get((r, p))
            if snap is None:
                continue
            pa = answer(snap, task)
            if pa is None:
                continue
            obs[r].append(pa)
            st[r]["D"] += 1
            if eq(pa, ans[r]):
                st[r]["retain"] += 1
            else:
                st[r]["flip"] += 1
        if st[r]["D"] > 0 and corr(r) == 1:
            committed = r
            break
    return comms


def main():
    ncomm = {}
    for name, rd, task, S, signal in SETTINGS:
        docs = []
        for qid in sorted(non_unanimous_qids(rd / "predebate_n6", task)):
            pf = rd / "predebate_n6" / ("%s.json" % qid)
            ef = rd / "exhaustive_d1_n6" / ("%s.json" % qid)
            if pf.exists() and ef.exists():
                docs.append((json.loads(pf.read_text()), json.loads(ef.read_text())))
        for n in N_GRID:
            total = 0
            for pre, exh in docs:
                sr = [a["self_round"] for a in pre["agents"][:n]]
                ans = [answer(x, task) for x in sr]
                probe = {}
                for ag in exh["agents"]:
                    if ag["agent_id"] >= n:
                        continue
                    for pr in ag.get("probes", []):
                        if pr["peer_id"] < n:
                            probe[(ag["agent_id"], pr["peer_id"])] = pr["post_debate_snapshot"]
                total += replay(sr, probe, ans, task, S, signal, n)
            ncomm[(name, n)] = total / len(docs)

    names = [s[0] for s in SETTINGS]
    print("%3s %11s  %s" % ("N", "all-to-all", "  ".join("%12s" % x for x in names)))
    for n in N_GRID:
        print("%3d %11d  %s" % (n, n * (n - 1),
                                "  ".join("%12.2f" % ncomm[(x, n)] for x in names)))


if __name__ == "__main__":
    main()
