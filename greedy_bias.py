"""Greedy peer selection probes only the top-S disagreeing peers, so the SVR it
observes is an estimate. This compares it against the SVR computed from every
disagreeing peer in the exhaustive d=1 substrate. Output: stdout table."""
import json
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_loader import non_unanimous_qids
from math_canonicalizer import math_correct

ROOT = Path(__file__).resolve().parent
SETTINGS = [
    ("GPT-OSS-120B", "IMO", "math", ROOT / "runs/imobench/gpt-oss-120b", "svr_mad_n6_P2_perplexity"),
    ("GPT-OSS-120B", "HLE", "mc", ROOT / "runs/hle/gpt-oss-120b", "svr_mad_n6_P2_perplexity"),
    ("DeepSeek-V3.1", "IMO", "math", ROOT / "runs/imobench/deepseek-v3.1", "svr_mad_n6_P3_min_logprob"),
    ("DeepSeek-V3.1", "HLE", "mc", ROOT / "runs/hle/deepseek-v3.1", "svr_mad_n6_P3_min_logprob"),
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


def full_svr(pre, exh, task):
    """receiver -> SVR over every disagreeing peer."""
    agents = pre["agents"]
    n = len(agents)
    pans = [snap_answer(a["self_round"], task) for a in agents]
    lut = {(a["agent_id"], pr["peer_id"]): pr["post_debate_snapshot"]
           for a in exh["agents"] for pr in a["probes"]}
    out = {}
    for i in range(n):
        r = c = 0
        for j in range(n):
            if j == i or equiv(pans[i], pans[j], task):
                continue
            snap = lut.get((i, j))
            if snap is None:
                continue
            if equiv(snap_answer(snap, task), pans[i], task):
                r += 1
            else:
                c += 1
        if r + c:
            out[i] = (r - c) / (r + c)
    return out, pans


def greedy_svr(svr_doc, pans, task):
    """receiver -> SVR over the probes SVR-MAD actually fired."""
    out = {}
    for ag in svr_doc["agents"]:
        i = ag["agent_id"]
        r = c = 0
        for pr in ag.get("probes") or []:
            if equiv(snap_answer(pr["post_debate_snapshot"], task), pans[i], task):
                r += 1
            else:
                c += 1
        if r + c:
            out[i] = (r - c) / (r + c)
    return out


def main():
    for llm, ds, task, rd, svr_subdir in SETTINGS:
        biases, le, agree = [], 0, 0
        for qid in sorted(non_unanimous_qids(rd / "predebate_n6", task)):
            pf = rd / "predebate_n6" / ("%s.json" % qid)
            ef = rd / "exhaustive_d1_n6" / ("%s.json" % qid)
            sf = rd / svr_subdir / ("%s.json" % qid)
            if not (pf.exists() and ef.exists() and sf.exists()):
                continue
            pre = json.loads(pf.read_text())
            fmap, pans = full_svr(pre, json.loads(ef.read_text()), task)
            gmap = greedy_svr(json.loads(sf.read_text()), pans, task)
            for i, gv in gmap.items():
                if i not in fmap:
                    continue
                fv = fmap[i]
                biases.append(gv - fv)
                le += (gv <= fv + 1e-9)
                agree += ((gv >= 1.0) == (fv >= 1.0))
        k = len(biases)
        print("%-13s / %-3s  receivers=%4d   mean(greedy - full) %+.3f   "
              "greedy <= full %.1f%%   accept_agrees %.1f%%"
              % (llm, ds, k, sum(biases) / k, 100 * le / k, 100 * agree / k))


if __name__ == "__main__":
    main()
