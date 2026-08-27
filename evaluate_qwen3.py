"""Preliminary evaluation on Qwen3 backbones: Self Consistency vs SVR-MAD
(P=3, min-LL prior) with 4 agents on IMO-AnswerBench, non-unanimous-at-round-0
subset. Accounting follows evaluate_runs.py. Output: stdout table."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_runs as ev
from data_loader import non_unanimous_qids

BACKBONES = [("Qwen3-235B", "qwen3-235b"), ("Qwen3-32B", "qwen3-32b")]
SVR_MAD_SUBDIR = "svr_mad_n4_P3_min_logprob"


def row(label, m):
    print("  %-18s NComm=%6.2f  Tok(K)=%7.2f  Acc=%6.2f%%"
          % (label, m["ncomm"], m["tok_k"], 100 * m["acc"]))


def main():
    for llm, slug in BACKBONES:
        rd = ev.ROOT / "runs/imobench" / slug
        subset = non_unanimous_qids(rd / "predebate_n4", "math")
        pre = ev.load_runs(rd / "predebate_n4", subset)
        print("%s / IMO   n=%d" % (llm, len(subset)))
        row("Self Consistency", ev.evaluate_self_consistency(pre, "math"))
        row("SVR-MAD", ev.evaluate_svr_mad(pre, ev.load_runs(rd / SVR_MAD_SUBDIR, subset), "math"))
        print()


if __name__ == "__main__":
    main()
