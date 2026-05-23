"""Reproduce the SVR-MAD headline table: per-question NComm / Tok(K) /
Acc for 5 methods x 4 (LLM, dataset) settings, restricted to the
non-unanimous-at-round-0 subset."""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from data_loader import non_unanimous_qids
from math_canonicalizer import math_correct

ROOT = Path(__file__).parent

AGREEMENT_THRESHOLD = 5  # Round-1 super-majority that triggers early-stop.
SID_SKIP_RATES = [90, 80, 70, 60, 50, 40, 30, 20, 10]

SETTINGS = [
    {"llm": "GPT-OSS-120B",  "dataset": "IMO", "task": "math",
     "runs_dir": ROOT / "runs/imobench/gpt-oss-120b",
     "svr_mad_subdir": "svr_mad_n6_P2_perplexity"},
    {"llm": "GPT-OSS-120B",  "dataset": "HLE", "task": "mc",
     "runs_dir": ROOT / "runs/hle/gpt-oss-120b",
     "svr_mad_subdir": "svr_mad_n6_P2_perplexity"},
    {"llm": "DeepSeek-V3.1", "dataset": "IMO", "task": "math",
     "runs_dir": ROOT / "runs/imobench/deepseek-v3.1",
     "svr_mad_subdir": "svr_mad_n6_P3_min_logprob"},
    {"llm": "DeepSeek-V3.1", "dataset": "HLE", "task": "mc",
     "runs_dir": ROOT / "runs/hle/deepseek-v3.1",
     "svr_mad_subdir": "svr_mad_n6_P3_min_logprob"},
]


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
    """Canonical R0 MV winner per qid, used as the tiebreak prior for later MVs."""
    answers = [snap_answer(ag["self_round"], task) for ag in predebate["agents"]]
    winner, _ = _mv_pick(answers)
    return winner


def self_round_tokens(predebate_doc):
    t = 0
    for ag in predebate_doc["agents"]:
        sr = ag.get("self_round") or {}
        t += (sr.get("input_tokens") or 0) + (sr.get("output_tokens") or 0)
    return t


def snap_tokens(snap):
    if not snap:
        return 0
    return (snap.get("input_tokens") or 0) + (snap.get("output_tokens") or 0)


def load_runs(dirpath, subset):
    out = {}
    if not dirpath.exists():
        return out
    for qid in sorted(subset):
        f = dirpath / f"{qid}.json"
        if f.exists():
            out[qid] = json.loads(f.read_text())
    return out


def _eval_2round_es(r1_answers, r2_answers, r1_in, r1_out, r2_in, r2_out,
                    r1_comms, r2_comms, gold, prior):
    """Round-1 MV; if it reaches the super-majority threshold, stop early and
    use round-1 totals. Otherwise use round-2 MV with round-1 + round-2 totals."""
    r1_winner, r1_count = _mv_pick(r1_answers, prior=prior)
    if r1_count >= AGREEMENT_THRESHOLD:
        return (r1_winner == gold), r1_in, r1_out, r1_comms
    r2_winner, _ = _mv_pick(r2_answers, prior=prior)
    return (r2_winner == gold), r1_in + r2_in, r1_out + r2_out, r1_comms + r2_comms


# ---------- methods ----------

def evaluate_self_consistency(predebates, task):
    n_correct, n, sum_tok = 0, 0, 0
    for qid, d in predebates.items():
        n += 1
        gold = gold_for(d, task)
        answers = [snap_answer(ag["self_round"], task) for ag in d["agents"]]
        sum_tok += self_round_tokens(d)
        winner, _ = _mv_pick(answers)
        if winner is not None and winner == gold:
            n_correct += 1
    if not n:
        return None
    return {"n": n, "ncomm": 0.0, "tok_k": sum_tok / n / 1000, "acc": n_correct / n}


def evaluate_s2mad(predebates, s2mad_runs, task):
    n_correct, n, sum_tok, sum_comm = 0, 0, 0, 0
    for qid, doc in s2mad_runs.items():
        pre = predebates.get(qid)
        if pre is None:
            continue
        n += 1
        gold = gold_for(doc, task)
        prior = round0_mv_canonical(pre, task)
        r1_ans = [snap_answer(ag["rounds"][0]["post_debate_snapshot"], task)
                  for ag in doc["agents"]]
        r2_ans = [snap_answer(ag["rounds"][1]["post_debate_snapshot"], task)
                  for ag in doc["agents"]]
        r1_in = sum(snap_tokens(ag["rounds"][0].get("post_debate_snapshot"))
                    for ag in doc["agents"])  # naming kept for clarity below
        # split in/out properly:
        r1_in = sum((ag["rounds"][0].get("post_debate_snapshot") or {}).get("input_tokens") or 0
                    for ag in doc["agents"])
        r1_out = sum((ag["rounds"][0].get("post_debate_snapshot") or {}).get("output_tokens") or 0
                     for ag in doc["agents"])
        r2_in = sum((ag["rounds"][1].get("post_debate_snapshot") or {}).get("input_tokens") or 0
                    for ag in doc["agents"])
        r2_out = sum((ag["rounds"][1].get("post_debate_snapshot") or {}).get("output_tokens") or 0
                     for ag in doc["agents"])
        r1_comms = sum(len(ag["rounds"][0].get("peers_received_from") or [])
                       for ag in doc["agents"])
        r2_comms = sum(len(ag["rounds"][1].get("peers_received_from") or [])
                       for ag in doc["agents"])
        correct, in_tok, out_tok, comms = _eval_2round_es(
            r1_ans, r2_ans, r1_in, r1_out, r2_in, r2_out, r1_comms, r2_comms,
            gold, prior,
        )
        if correct:
            n_correct += 1
        sum_tok += self_round_tokens(pre) + in_tok + out_tok
        sum_comm += comms
    if not n:
        return None
    return {"n": n, "ncomm": sum_comm / n, "tok_k": sum_tok / n / 1000,
            "acc": n_correct / n}


def _gd_intra_inter_comms(doc):
    """For GroupDebate: per round, count intra (per-receiver) + inter (group-level)."""
    # Infer group set from any agent's intra_group_peers + agent_id.
    groups = set()
    for ag in doc["agents"]:
        if not ag["rounds"]:
            continue
        peers = ag["rounds"][0].get("intra_group_peers") or []
        groups.add(frozenset([ag["agent_id"], *peers]))
    n_groups = len(groups)
    inter_per_round = n_groups * (n_groups - 1) if n_groups > 1 else 0
    per_round = []
    for r in range(len(doc["agents"][0]["rounds"])):
        intra = sum(len(ag["rounds"][r].get("intra_group_peers") or []) for ag in doc["agents"])
        per_round.append(intra + inter_per_round)
    return per_round


def evaluate_groupdebate(predebates, gd_runs, task):
    n_correct, n, sum_tok, sum_comm = 0, 0, 0, 0
    for qid, doc in gd_runs.items():
        pre = predebates.get(qid)
        if pre is None:
            continue
        n += 1
        gold = gold_for(doc, task)
        prior = round0_mv_canonical(pre, task)
        r1_ans = [snap_answer(ag["rounds"][0]["post_debate_snapshot"], task)
                  for ag in doc["agents"]]
        r2_ans = [snap_answer(ag["rounds"][1]["post_debate_snapshot"], task)
                  for ag in doc["agents"]]
        def tok_sum(r, key, kind):
            return sum((ag["rounds"][r].get(key) or {}).get(kind) or 0
                       for ag in doc["agents"])
        r1_in = tok_sum(0, "intra_group_snapshot", "input_tokens") + tok_sum(0, "post_debate_snapshot", "input_tokens")
        r1_out = tok_sum(0, "intra_group_snapshot", "output_tokens") + tok_sum(0, "post_debate_snapshot", "output_tokens")
        r2_in = tok_sum(1, "intra_group_snapshot", "input_tokens") + tok_sum(1, "post_debate_snapshot", "input_tokens")
        r2_out = tok_sum(1, "intra_group_snapshot", "output_tokens") + tok_sum(1, "post_debate_snapshot", "output_tokens")
        comm_per_round = _gd_intra_inter_comms(doc)
        correct, in_tok, out_tok, comms = _eval_2round_es(
            r1_ans, r2_ans, r1_in, r1_out, r2_in, r2_out,
            comm_per_round[0], comm_per_round[1], gold, prior,
        )
        if correct:
            n_correct += 1
        sum_tok += self_round_tokens(pre) + in_tok + out_tok
        sum_comm += comms
    if not n:
        return None
    return {"n": n, "ncomm": sum_comm / n, "tok_k": sum_tok / n / 1000,
            "acc": n_correct / n}


def evaluate_sid_at(predebates, sid_runs, task, skip_rate):
    """SID-ET with a fixed skip rate.

    Sort questions by agent-0 self_round.logprob_stats.perplexity ascending
    (most confident first). Top skip_rate% skip MAD entirely (use R0 MV).
    Non-skipped questions run all-to-all (N*(N-1) comms per round) with the
    same round-1 super-majority early-stop as the other baselines.
    """
    def perp(qid):
        sr0 = predebates[qid]["agents"][0]["self_round"]
        return (sr0.get("logprob_stats") or {}).get("perplexity") or float("inf")
    qids = list(predebates.keys())
    qids_sorted = sorted(qids, key=perp)
    n_skip = int(round(skip_rate / 100.0 * len(qids_sorted)))
    skipped = set(qids_sorted[:n_skip])

    n_correct, n, sum_tok, sum_comm = 0, 0, 0, 0
    for qid, pre in predebates.items():
        n += 1
        gold = gold_for(pre, task)
        prior = round0_mv_canonical(pre, task)
        n_agents = len(pre["agents"])
        if qid in skipped:
            # Gate fires; no debate. Use R0 MV (the gate IS the prior, no tiebreak).
            answers = [snap_answer(ag["self_round"], task) for ag in pre["agents"]]
            winner, _ = _mv_pick(answers)
            if winner is not None and winner == gold:
                n_correct += 1
            sum_tok += self_round_tokens(pre)
            continue
        sid = sid_runs.get(qid)
        if sid is None:
            continue
        r1_ans = [snap_answer(ag["rounds"][0]["post_debate_snapshot"], task)
                  for ag in sid["agents"]]
        r2_ans = [snap_answer(ag["rounds"][1]["post_debate_snapshot"], task)
                  for ag in sid["agents"]]
        def tok_sum(r, kind):
            return sum((ag["rounds"][r].get("post_debate_snapshot") or {}).get(kind) or 0
                       for ag in sid["agents"])
        r1_in = tok_sum(0, "input_tokens"); r1_out = tok_sum(0, "output_tokens")
        r2_in = tok_sum(1, "input_tokens"); r2_out = tok_sum(1, "output_tokens")
        r_comms = n_agents * (n_agents - 1)
        correct, in_tok, out_tok, comms = _eval_2round_es(
            r1_ans, r2_ans, r1_in, r1_out, r2_in, r2_out,
            r_comms, r_comms, gold, prior,
        )
        if correct:
            n_correct += 1
        sum_tok += self_round_tokens(pre) + in_tok + out_tok
        sum_comm += comms
    return {"n": n, "ncomm": sum_comm / n, "tok_k": sum_tok / n / 1000,
            "acc": n_correct / n, "skip_rate": skip_rate}


def evaluate_sid_with_tuning(predebates, sid_runs, task, svr_tok_k, svr_acc):
    """Algorithm 2: scan 90..10; return at the first rate where SID-ET reaches
    SVR-MAD's accuracy or exceeds its token cost; otherwise return 10."""
    for r in SID_SKIP_RATES:
        m = evaluate_sid_at(predebates, sid_runs, task, r)
        if m["acc"] >= svr_acc or m["tok_k"] > svr_tok_k:
            return m
    return evaluate_sid_at(predebates, sid_runs, task, 10)


def evaluate_svr_mad(predebates, svr_runs, task):
    """SVR-MAD: top-level final_answer; correctness via math_correct vs raw
    ground_truth_answer (matches upstream eval_css's `equiv`)."""
    n_correct, n, sum_tok, sum_comm = 0, 0, 0, 0
    for qid, doc in svr_runs.items():
        pre = predebates.get(qid)
        if pre is None:
            continue
        n += 1
        sum_tok += self_round_tokens(pre)
        sum_tok += (doc.get("total_input_tokens") or 0) + (doc.get("total_output_tokens") or 0)
        sum_comm += int(doc.get("comms_used") or 0)
        pred = doc.get("final_answer")
        gt = doc.get("ground_truth_answer")
        if pred is not None:
            if task == "math":
                if math_correct(pred, gt):
                    n_correct += 1
            else:
                if str(pred).strip() == str(gt).strip():
                    n_correct += 1
    if not n:
        return None
    return {"n": n, "ncomm": sum_comm / n, "tok_k": sum_tok / n / 1000,
            "acc": n_correct / n}


# ---------- driver ----------

def fmt(r):
    if r is None:
        return f"{'-':>10} {'-':>9} {'-':>9}"
    return f"{r['ncomm']:>10.2f} {r['tok_k']:>9.2f} {r['acc']*100:>8.2f}%"


def main():
    print(f"\n{'LLM':<15} {'Method':<20} "
          f"{'IMO NComm':>10} {'IMO Tok':>9} {'IMO Acc':>9}  "
          f"{'HLE NComm':>10} {'HLE Tok':>9} {'HLE Acc':>9}")
    print("-" * 102)

    by_llm = {}
    for s in SETTINGS:
        subset = non_unanimous_qids(s["runs_dir"] / "predebate_n6", s["task"])
        runs_dir = s["runs_dir"]
        task = s["task"]
        predebates = load_runs(runs_dir / "predebate_n6", subset)
        sid_runs = load_runs(runs_dir / "sid_a2a_n6d2", subset)
        s2_runs = load_runs(runs_dir / "s2mad_n6d2", subset)
        gd_runs = load_runs(runs_dir / "groupdebate_n6d2", subset)
        svr_runs = load_runs(runs_dir / s["svr_mad_subdir"], subset)

        per_method = {}
        per_method["Self Consistency"] = evaluate_self_consistency(predebates, task)
        per_method["GroupDebate"] = evaluate_groupdebate(predebates, gd_runs, task)
        per_method["S2-MAD"] = evaluate_s2mad(predebates, s2_runs, task)
        per_method["SVR-MAD"] = evaluate_svr_mad(predebates, svr_runs, task)
        if per_method["SVR-MAD"]:
            per_method["SID-ET"] = evaluate_sid_with_tuning(
                predebates, sid_runs, task,
                per_method["SVR-MAD"]["tok_k"], per_method["SVR-MAD"]["acc"],
            )
        else:
            per_method["SID-ET"] = None
        by_llm.setdefault(s["llm"], {})[s["dataset"]] = per_method

    order = ["Self Consistency", "GroupDebate", "SID-ET", "S2-MAD", "SVR-MAD"]
    for llm in by_llm:
        print()
        for method in order:
            imo = by_llm[llm].get("IMO", {}).get(method)
            hle = by_llm[llm].get("HLE", {}).get(method)
            label = method
            if method == "SID-ET":
                sr_imo = imo and imo.get("skip_rate")
                sr_hle = hle and hle.get("skip_rate")
                label = f"SID-ET (sk {sr_imo}/{sr_hle})"
            print(f"{llm:<15} {label:<20} {fmt(imo)}  {fmt(hle)}")
    print()


if __name__ == "__main__":
    main()
