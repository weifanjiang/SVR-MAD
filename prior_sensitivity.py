"""Sensitivity of SVR-MAD to the pre-debate prior signal. Replays each setting
over the exhaustive d=1 substrate under all three prior signals and reports the
largest movement in accuracy, communications, and tokens. Output: stdout table."""
import json
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_loader import non_unanimous_qids
from math_canonicalizer import math_correct
from svr_mad import rank_agents_by_prior

PRIORS = ["perplexity", "min_logprob", "confidence"]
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


def equiv(a, b, task):
    if a is None or b is None:
        return a is None and b is None
    if task == "math":
        return _eq_math(str(a), str(b))
    return str(a).strip() == str(b).strip()


def snap_answer(snap, task):
    if task == "math":
        return snap.get("parsed_math_answer") or snap.get("boxed_answer")
    return snap.get("boxed_answer")


def peer_key(self_rounds, j, signal):
    ls = self_rounds[j].get("logprob_stats") or {}
    if signal == "perplexity":
        return ls.get("perplexity") or float("inf")
    if signal == "min_logprob":
        return -(ls.get("min_logprob") or float("-inf"))
    return -(self_rounds[j].get("confidence") or 0)


def clusters(pans, task):
    reps, counts = [], []
    for a in pans:
        if a is None:
            continue
        for idx, r in enumerate(reps):
            if equiv(a, r, task):
                counts[idx] += 1
                break
        else:
            reps.append(a)
            counts.append(1)
    return len(reps), (max(counts) if counts else 0)


def mv(items, task, prior=None):
    items = [x for x in items if x is not None]
    if not items:
        return prior
    cnt = []
    for x in items:
        for e in cnt:
            if equiv(x, e[0], task):
                e[1] += 1
                break
        else:
            cnt.append([x, 1])
    top = max(e[1] for e in cnt)
    cands = [e[0] for e in cnt if e[1] == top]
    if len(cands) == 1:
        return cands[0]
    if prior is not None and any(equiv(prior, x, task) for x in cands):
        return prior
    return sorted(map(str, cands))[0]


class State:
    __slots__ = ("aid", "prank", "D", "r", "c", "debated")

    def __init__(self, aid, prank):
        self.aid, self.prank, self.D, self.r, self.c = aid, prank, 0, 0, 0
        self.debated = set()

    def corr(self):
        return (self.r - self.c) / self.D if self.D > 0 else -self.prank


def replay(pre, exh, task, S, C, prior_signal, peer_signal, tau=1.0):
    agents = pre["agents"]
    n = len(agents)
    self_rounds = [a["self_round"] for a in agents]
    pans = [snap_answer(sr, task) for sr in self_rounds]
    lut = {(a["agent_id"], pr["peer_id"]): pr["post_debate_snapshot"]
           for a in exh["agents"] for pr in a["probes"]}
    prank = {a: r for r, a in enumerate(rank_agents_by_prior(self_rounds, prior_signal))}
    states = [State(i, prank[i]) for i in range(n)]
    k, m = clusters(pans, task)
    budget = S * (k + m)
    probes = {i: [] for i in range(n)}
    comms = dtok = 0
    committed = None

    def pick():
        cand = [s for s in states
                if len(s.debated) < S
                and any(j != s.aid and not equiv(pans[s.aid], pans[j], task)
                        and j not in s.debated for j in range(n))]
        return max(cand, key=lambda s: s.corr()) if cand else None

    while comms < budget:
        ar = pick()
        if ar is None:
            break
        A = ar.aid
        avail = sorted([j for j in range(n)
                        if j != A and not equiv(pans[A], pans[j], task) and j not in ar.debated],
                       key=lambda j: peer_key(self_rounds, j, peer_signal))
        fire = avail[:min(S - len(ar.debated), budget - comms)]
        if not fire:
            continue
        for p in fire:
            snap = lut.get((A, p))
            comms += 1
            ar.debated.add(p)
            if snap is None:
                continue
            dtok += (snap.get("input_tokens") or 0) + (snap.get("output_tokens") or 0)
            post = snap_answer(snap, task)
            probes[A].append(post)
            ar.D += 1
            if equiv(post, pans[A], task):
                ar.r += 1
            else:
                ar.c += 1
        if ar.D >= C and ar.corr() >= tau:
            committed = A
            break

    if committed is not None:
        final = pans[committed]
    else:
        per_agent = [mv(probes[i], task, prior=pans[i]) for i in range(n)]
        final = mv(per_agent, task, prior=mv(pans, task))
    ok = final is not None and equiv(final, pre["ground_truth_answer"], task)
    dtok += sum((sr.get("input_tokens") or 0) + (sr.get("output_tokens") or 0)
                for sr in self_rounds)
    return bool(ok), comms, dtok


def main():
    for llm, ds, task, rd, ref, S, C in SETTINGS:
        items = []
        for qid in sorted(non_unanimous_qids(rd / "predebate_n6", task)):
            pf = rd / "predebate_n6" / ("%s.json" % qid)
            ef = rd / "exhaustive_d1_n6" / ("%s.json" % qid)
            if pf.exists() and ef.exists():
                items.append((json.loads(pf.read_text()), json.loads(ef.read_text())))
        acc, nc, tk = [], [], []
        for prior in PRIORS:
            res = [replay(pre, exh, task, S, C, prior, ref) for pre, exh in items]
            n = len(res)
            acc.append(100 * sum(r[0] for r in res) / n)
            nc.append(sum(r[1] for r in res) / n)
            tk.append(sum(r[2] for r in res) / n / 1000)
        print("%-13s / %-3s  n=%3d   max spread: "
              "acc %.2f pp   NComm %.1f%%   Tok %.1f%%"
              % (llm, ds, len(items), max(acc) - min(acc),
                 (max(nc) - min(nc)) / min(nc) * 100,
                 (max(tk) - min(tk)) / min(tk) * 100))


if __name__ == "__main__":
    main()
