"""Does surviving every challenge predict correctness? For each receiver with at
least one disagreeing peer, computes SVR over all of them from the exhaustive
d=1 substrate and splits by SVR=1 vs SVR<1. Output: stdout table."""
import json
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_loader import non_unanimous_qids
from math_canonicalizer import math_correct

ROOT = Path(__file__).resolve().parent
SETTINGS = [
    ("GPT-OSS-120B", "IMO", "math", ROOT / "runs/imobench/gpt-oss-120b"),
    ("DeepSeek-V3.1", "IMO", "math", ROOT / "runs/imobench/deepseek-v3.1"),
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


def receivers(pre, exh, task):
    """Yield (svr, receiver_is_correct) for every receiver with a disagreeing peer."""
    gt = pre["ground_truth_answer"]
    agents = pre["agents"]
    n = len(agents)
    pans = [snap_answer(a["self_round"], task) for a in agents]
    lut = {(a["agent_id"], pr["peer_id"]): pr["post_debate_snapshot"]
           for a in exh["agents"] for pr in a["probes"]}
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
            yield (r - c) / (r + c), bool(pans[i] is not None and equiv(pans[i], gt, task))


def main():
    for llm, ds, task, rd in SETTINGS:
        survived, survived_ok, revised, revised_ok = 0, 0, 0, 0
        for qid in sorted(non_unanimous_qids(rd / "predebate_n6", task)):
            pf = rd / "predebate_n6" / ("%s.json" % qid)
            ef = rd / "exhaustive_d1_n6" / ("%s.json" % qid)
            if not (pf.exists() and ef.exists()):
                continue
            pre, exh = json.loads(pf.read_text()), json.loads(ef.read_text())
            for svr, ok in receivers(pre, exh, task):
                if svr >= 1.0:
                    survived += 1
                    survived_ok += ok
                else:
                    revised += 1
                    revised_ok += ok
        p1 = 100 * survived_ok / survived
        p0 = 100 * revised_ok / revised
        print("%-13s / %-3s  receivers=%4d   P(correct|SVR=1) %.1f%% (n=%4d)   "
              "P(correct|SVR<1) %.1f%% (n=%4d)   ratio %.1fx"
              % (llm, ds, survived + revised, p1, survived, p0, revised, p1 / p0))


if __name__ == "__main__":
    main()
