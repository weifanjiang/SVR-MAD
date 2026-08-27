"""Sensitivity of SVR-MAD to the pre-debate prior signal. Replays each setting
over the exhaustive d=1 substrate under all three prior signals and reports a
paired McNemar test on accuracy and the largest movement in communications and
tokens. Output: stdout table."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_loader import non_unanimous_qids
from peer_sensitivity import SETTINGS, replay
from significance import mcnemar

PRIORS = ["perplexity", "min_logprob", "confidence"]


def main():
    for llm, ds, task, rd, ref, S, C in SETTINGS:
        items = {}
        for qid in sorted(non_unanimous_qids(rd / "predebate_n6", task)):
            pf = rd / "predebate_n6" / ("%s.json" % qid)
            ef = rd / "exhaustive_d1_n6" / ("%s.json" % qid)
            if pf.exists() and ef.exists():
                items[qid] = (json.loads(pf.read_text()), json.loads(ef.read_text()))
        res = {prior: {q: replay(pre, exh, task, S, C, prior, prior, "signal")
                       for q, (pre, exh) in items.items()}
               for prior in PRIORS}
        qids = sorted(items)
        base = np.array([float(res[ref][q][0]) for q in qids])
        min_p = 1.0
        for prior in PRIORS:
            if prior == ref:
                continue
            alt = np.array([float(res[prior][q][0]) for q in qids])
            min_p = min(min_p, mcnemar(alt, base)[2])
        nc = [sum(v[1] for v in res[prior].values()) / len(qids) for prior in PRIORS]
        tk = [sum(v[2] for v in res[prior].values()) / len(qids) for prior in PRIORS]
        print("%-13s / %-3s  n=%3d   smallest McNemar p=%.3f   "
              "dNComm=%.1f%%   dTok=%.1f%%"
              % (llm, ds, len(qids), min_p,
                 (max(nc) - min(nc)) / min(nc) * 100,
                 (max(tk) - min(tk)) / min(tk) * 100))


if __name__ == "__main__":
    main()
