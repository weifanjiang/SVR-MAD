"""GroupDebate grouping comparison: two groups of three vs three groups of two,
measured against SVR-MAD on the non-unanimous-at-round-0 subset. Accounting
follows evaluate_runs.py. Output: stdout table."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_runs as ev
from data_loader import non_unanimous_qids

GROUPINGS = [("GroupDebate (3,3)", "groupdebate_n6d2"),
             ("GroupDebate (2,2,2)", "groupdebate_n6d2_g222")]


def row(label, m):
    print("  %-21s NComm=%6.2f  Tok(K)=%7.2f  Acc=%6.2f%%"
          % (label, m["ncomm"], m["tok_k"], 100 * m["acc"]))


def main():
    for s in ev.SETTINGS:
        rd, task = s["runs_dir"], s["task"]
        subset = non_unanimous_qids(rd / "predebate_n6", task)
        pre = ev.load_runs(rd / "predebate_n6", subset)
        print("%s / %s   n=%d" % (s["llm"], s["dataset"], len(subset)))
        for label, sub in GROUPINGS:
            row(label, ev.evaluate_groupdebate(pre, ev.load_runs(rd / sub, subset), task))
        row("SVR-MAD", ev.evaluate_svr_mad(pre, ev.load_runs(rd / s["svr_mad_subdir"], subset), task))
        print()


if __name__ == "__main__":
    main()
