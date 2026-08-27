"""SVR-MAD: initialize each agent's correctness score from a pre-debate
prior, then repeatedly pick the highest-score agent that still has
undebated disagreeing peers as receiver and challenge it with up to S of
them, updating its score by SVR = (retain - flip) / D. An answer is
accepted once it survives every judged challenge from min(C, available
disagreeing peers) peers"""

import argparse
import asyncio
import logging
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm

from api_client import BedrockClient
from credentials import get_api_key
from data_loader import load_predebate
from debate_io import already_done, read_predebate_config, write_debate_result
from math_canonicalizer import MathCanonicalizer, canon
from peer_msg import build_peer_block, peer_message, pick_header
from prompt_template import QUERY_TEMPLATE_MATH, QUERY_TEMPLATE_MC

TEMPLATES = {"math": QUERY_TEMPLATE_MATH, "mc": QUERY_TEMPLATE_MC}

log = logging.getLogger("svr_mad")


def parse_args():
    p = argparse.ArgumentParser(description="SVR-MAD: probe + commit + fallback.")
    p.add_argument("--predebate-dir", required=True, dest="predebate_dir")
    p.add_argument("--P", type=int, default=2, help="Probes per agent (default 2).")
    p.add_argument("--prior-signal", choices=["perplexity", "min_logprob", "confidence"],
                   default="perplexity", dest="prior_signal",
                   help="Agent iteration order. perplexity asc (low=confident first); "
                        "min_logprob desc (high=confident); confidence desc.")
    p.add_argument("--peer-signal",
                   choices=["perplexity", "min_logprob", "confidence", "corr", "corr_init"],
                   default="corr_init", dest="peer_signal",
                   help="Within-agent cross-peer rank. Most-confident-first: "
                        "perplexity asc, min_logprob desc, confidence desc; "
                        "corr = live correctness score, corr_init = its "
                        "initialization (the --prior-signal ordering).")
    p.add_argument("--budget", type=int, default=None,
                   help="Max LLM calls per question. Overrides --budget-rule.")
    p.add_argument("--budget-rule", choices=["fixed", "clusters"], default="clusters",
                   dest="budget_rule",
                   help="If --budget is not set: fixed=n*P (uncapped); "
                        "clusters=P*(n_distinct_answers + max_cluster).")
    p.add_argument("--tiebreak", choices=["round0_mv", "layered_mv"], default="layered_mv",
                   help="Fallback when no agent commits. Default layered_mv.")
    p.add_argument("--acceptance-thres", type=float, default=1.0, dest="acceptance_thres",
                   help="Acceptance threshold tau: commit when Corr[A_r] >= tau (default 1.0).")
    p.add_argument("--min-peers-to-accept", type=int, default=None, dest="min_peers_to_accept",
                   help="Minimum probes C required before commit. Defaults to --P.")
    p.add_argument("--include-reasoning", action="store_true", dest="include_reasoning")
    p.add_argument("--only-non-unanimous", action="store_true", dest="only_non_unanimous")
    p.add_argument("--convert-math-answers", action="store_true", dest="convert_math_answers",
                   help="Math only: cluster boxed_answers by math equivalence so the "
                        "cross filter, commit check, and MV fallback all run on canonical "
                        "strings. Every snapshot gets parsed_math_answer.")
    p.add_argument("--peer-header",
                   choices=["math_full", "math_full_strong", "mc_full", "mc_full_strong"],
                   default=None)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--top-p", type=float, default=None, dest="top_p")
    p.add_argument("--top-k", type=int, default=None, dest="top_k")
    p.add_argument("--max-tokens", type=int, default=None, dest="max_tokens")
    p.add_argument("--reasoning-effort", choices=["low", "medium", "high"],
                   default=None, dest="reasoning_effort")
    p.add_argument("--seed-base", type=int, default=None, dest="seed_base",
                   help="Per-call seed = seed_base + receiver*100 + peer; omit for unseeded.")
    p.add_argument("--concurrent-queries", type=int, default=3, dest="concurrent_queries")
    p.add_argument("--concurrent-requests", type=int, default=20, dest="concurrent_requests")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--output-dir", default=None, dest="output_dir")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    if args.min_peers_to_accept is None:
        args.min_peers_to_accept = args.P
    return args


def setup_logging(out_dir, verbose):
    log.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.DEBUG if verbose else logging.INFO)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(out_dir / "svr_mad_run.log")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    log.handlers = [sh, fh]


def resolve_config(args, pre):
    pick = lambda override, fallback: override if override is not None else fallback
    return {
        "model": pre["model"],
        "model_api_id": pre["model_api_id"],
        "task": pre["task"],
        "dataset": pre["dataset"],
        "n": pre["n"],
        "temperature": pick(args.temperature, pre["temperature"]),
        "top_p": pick(args.top_p, pre["top_p"]),
        "top_k": pick(args.top_k, pre["top_k"]),
        "max_tokens": pick(args.max_tokens, pre["max_tokens"]),
        "reasoning_effort": pick(args.reasoning_effort, pre.get("reasoning_effort")),
    }


def rank_agents_by_prior(self_rounds, signal):
    """Most-confident-first order of agent ids."""
    n = len(self_rounds)
    if signal == "perplexity":
        return sorted(range(n), key=lambda i:
                      (self_rounds[i].get("logprob_stats") or {}).get("perplexity") or float("inf"))
    if signal == "min_logprob":
        return sorted(range(n), key=lambda i: -(
            (self_rounds[i].get("logprob_stats") or {}).get("min_logprob") or float("-inf")))
    if signal == "confidence":
        return sorted(range(n), key=lambda i: -(self_rounds[i].get("confidence") or 0))
    raise ValueError(f"unknown prior signal: {signal}")


def rank_cross(answers, self_rounds, n, i, signal, debated=None,
               corr_of=None, rank_of=None):
    """Most-challenging-first ordering of cross peers, excluding already-debated."""
    own = answers[i]
    skip = debated or set()
    cross = [j for j in range(n) if j != i and answers[j] != own and j not in skip]
    if signal == "corr":
        return sorted(cross, key=lambda j: -corr_of[j])
    if signal == "corr_init":
        return sorted(cross, key=lambda j: rank_of[j])
    if signal == "perplexity":
        return sorted(cross, key=lambda j:
                      (self_rounds[j].get("logprob_stats") or {}).get("perplexity") or float("inf"))
    if signal == "min_logprob":
        return sorted(cross, key=lambda j: -(
            (self_rounds[j].get("logprob_stats") or {}).get("min_logprob") or float("-inf")))
    return sorted(cross, key=lambda j: -(self_rounds[j].get("confidence") or 0))


def _mv(items, prior=None):
    """Majority vote with prior as tiebreak; lex-smallest if no prior fits."""
    items = [x for x in items if x is not None]
    if not items:
        return prior
    counts = Counter(items)
    top = max(counts.values())
    cands = [a for a, c in counts.items() if c == top]
    if len(cands) == 1:
        return cands[0]
    if prior is not None and prior in cands:
        return prior
    return sorted(cands)[0]


def apply_tiebreak(method, answers, probes_per_agent, n, answer_key):
    """`answer_key(snap)` returns the comparison key (canonical or raw) used
    consistently for `answers` and probe snapshots."""
    if method == "round0_mv":
        return _mv(answers)
    if method == "layered_mv":
        per_agent = []
        for i in range(n):
            probe_answers = [answer_key(pr["post_debate_snapshot"])
                             for pr in probes_per_agent.get(i, [])]
            per_agent.append(_mv(probe_answers, prior=answers[i]))
        return _mv(per_agent, prior=_mv(answers))
    raise ValueError(f"unknown tiebreak: {method}")


# --- Per-agent state --------------------------------------------------------
# D, r, c: probes observed, retentions, changes.
# debated: peer ids already probed for this receiver. Agent leaves the
# candidate pool when |debated| >= S (per-receiver quota) or no remaining
# disagreeing peers exist outside debated.
#
#   Corr[A] = SVR(D, r, c) = (r - c) / D   if D > 0
#           = Prior(A) = -prior_rank        otherwise

@dataclass
class AgentState:
    agent_id: int
    prior_rank: int
    D: int = 0
    r: int = 0
    c: int = 0
    debated: set = field(default_factory=set)


def corr_score(state):
    if state.D > 0:
        return (state.r - state.c) / state.D
    return -state.prior_rank


def pick_receiver(states, answers, n, strict):
    """A_r = argmax_A Corr[A] over agents with undebated disagreeing peers.
    Under a strict threshold (tau >= 1) one failed challenge makes acceptance
    impossible, so agents with c > 0 are excluded."""
    candidates = []
    for s in states:
        if strict and s.c > 0:
            continue
        own = answers[s.agent_id]
        if not any(j != s.agent_id and answers[j] != own and j not in s.debated
                   for j in range(n)):
            continue
        candidates.append(s)
    if not candidates:
        return None
    return max(candidates, key=corr_score)


async def run_one_question(client, query, predebate, cfg, args, header):
    n = cfg["n"]
    template = TEMPLATES[cfg["task"]]
    base_msg = template.format(Question=query["question"])
    self_rounds = [ag["self_round"] for ag in predebate["agents"][:n]]

    gt = query["answer"]
    do_convert = args.convert_math_answers and cfg["task"] == "math"
    if do_convert:
        canonicalizer = MathCanonicalizer(gt, seed=[sr.get("boxed_answer") for sr in self_rounds])
        parsed_gt = canon(gt)
    else:
        canonicalizer = None
        parsed_gt = gt

    def answer_key(snap_like):
        ans = snap_like.get("boxed_answer")
        if do_convert and ans is not None:
            return canonicalizer.mapping.get(ans, ans)
        return ans

    answers = [answer_key(sr) for sr in self_rounds]

    # Corr[A_i] = Prior(A_i).
    iter_order = rank_agents_by_prior(self_rounds, args.prior_signal)
    prior_rank_of = {a: r for r, a in enumerate(iter_order)}
    states = [AgentState(agent_id=i, prior_rank=prior_rank_of[i]) for i in range(n)]

    # Snapshot of top-S Disagree per receiver at t=0 (for output JSON only;
    # the loop re-derives peers dynamically against ar.debated each iteration).
    S = args.P
    corr_now = lambda: {j: corr_score(states[j]) for j in range(n)}
    probe_peers_planned = {
        i: rank_cross(answers, self_rounds, n, i, args.peer_signal,
                      corr_of=corr_now(), rank_of=prior_rank_of)[:S]
        for i in range(n)
    }

    # B_max = S * (k + m).
    if args.budget is not None:
        budget = args.budget
    elif args.budget_rule == "clusters":
        counts = Counter(a for a in answers if a is not None)
        n_clusters = len(counts)
        max_cluster = max(counts.values()) if counts else 0
        budget = S * (n_clusters + max_cluster)
    else:  # fixed
        budget = n * S
    # Force budget to a multiple of S so partial-batch tails can't fire.
    budget = (budget // S) * S

    probes_per_agent = {i: [] for i in range(n)}
    comms = 0
    committed_agent = None
    committed_answer = None

    async def fire_probe(receiver, peer):
        peer_items = [(peer, peer_message(self_rounds[peer],
                                          include_reasoning=args.include_reasoning))]
        peer_block = build_peer_block(peer_items, header)
        msgs = [
            {"role": "user", "content": base_msg},
            {"role": "assistant", "content": self_rounds[receiver].get("content") or ""},
            {"role": "user", "content": peer_block},
        ]
        seed = None if args.seed_base is None else args.seed_base + receiver * 100 + peer
        snap = await client.chat(
            model=cfg["model_api_id"],
            messages=msgs,
            temperature=cfg["temperature"], top_p=cfg["top_p"], top_k=cfg["top_k"],
            max_tokens=cfg["max_tokens"], seed=seed,
            reasoning_effort=cfg["reasoning_effort"],
        )
        if do_convert:
            snap["parsed_math_answer"] = canonicalizer.add(snap.get("boxed_answer"))
        return snap

    while comms < budget:
        # A_r = argmax_A Corr[A].
        ar = pick_receiver(states, answers, n, args.acceptance_thres >= 1.0)
        if ar is None:
            break
        A = ar.agent_id

        # P = top-S of (Disagree \ Debated[r]) by peer_signal.
        avail = rank_cross(answers, self_rounds, n, A, args.peer_signal, ar.debated,
                           corr_of=corr_now(), rank_of=prior_rank_of)
        remaining = budget - comms
        peers_to_fire = avail[: min(S, remaining)]
        if not peers_to_fire:
            continue

        # Probe peers; update Corr[A_r] = SVR(D, r, c).
        snaps = await asyncio.gather(*[fire_probe(A, p) for p in peers_to_fire])
        comms += len(snaps)
        own = answers[A]
        for p, snap in zip(peers_to_fire, snaps):
            probes_per_agent[A].append({"peer_id": p, "post_debate_snapshot": snap})
            ar.debated.add(p)
            pa = answer_key(snap)
            if pa is not None:
                ar.D += 1
                if pa == own:
                    ar.r += 1
                else:
                    ar.c += 1

        # Commit if Corr[A_r] >= tau, the receiver was challenged by
        # min(C, available disagreeing peers) peers, and >= 1 was judged.
        n_dis = sum(1 for j in range(n) if j != A and answers[j] != own)
        min_debated_requirement = min(args.min_peers_to_accept, n_dis)
        unparsed_responses = len(ar.debated) - ar.D
        if unparsed_responses > 0:
            # TODO: an unreadable response counts as a challenge but cannot be
            # judged, so it relaxes the requirement; revisit this choice.
            min_debated_requirement -= unparsed_responses
        if (len(ar.debated) >= min_debated_requirement
            and corr_score(ar) >= args.acceptance_thres):
            committed_agent = A
            committed_answer = own
            break

    # Refresh answers from the canonicalizer's current mapping before
    # tiebreaking; cluster lex-mins may have shifted as probes added members.
    if do_convert:
        answers_live = [answer_key(sr) for sr in self_rounds]
    else:
        answers_live = answers

    fallback_used = committed_answer is None
    final_answer = committed_answer
    if fallback_used:
        final_answer = apply_tiebreak(args.tiebreak, answers_live, probes_per_agent, n, answer_key)
    elif do_convert:
        final_answer = answers_live[committed_agent]

    # Re-stamp every probe snapshot's parsed_math_answer from the final mapping.
    if do_convert:
        for ps in probes_per_agent.values():
            for pr in ps:
                snap = pr["post_debate_snapshot"]
                ans = snap.get("boxed_answer")
                if ans is not None:
                    snap["parsed_math_answer"] = canonicalizer.mapping.get(ans)

    total_in = sum(pr["post_debate_snapshot"].get("input_tokens", 0)
                   for ps in probes_per_agent.values() for pr in ps)
    total_out = sum(pr["post_debate_snapshot"].get("output_tokens", 0)
                    for ps in probes_per_agent.values() for pr in ps)

    return {
        "query_id": query["id"],
        "question": query["question"],
        "ground_truth_answer": gt,
        "parsed_ground_truth_answer": parsed_gt,
        "extra": query["extra"],
        "algorithm": "svr_mad",
        "predebate_dir": args.predebate_dir,
        "config": {
            **cfg,
            "P": args.P,
            "prior_signal": args.prior_signal,
            "peer_signal": args.peer_signal,
            "budget": args.budget,
            "tiebreak": args.tiebreak,
            "acceptance_thres": args.acceptance_thres,
            "min_peers_to_accept": args.min_peers_to_accept,
            "include_reasoning": args.include_reasoning,
            "only_non_unanimous": args.only_non_unanimous,
            "peer_header_variant": args.peer_header,
            "seed_base": args.seed_base,
            "convert_math_answers": args.convert_math_answers,
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "final_answer": final_answer,
        "committed_agent": committed_agent,
        "fallback_used": fallback_used,
        "comms_used": comms,
        "comms_budget": budget,
        "agent_iter_order": iter_order,
        "agents": [
            {
                "agent_id": i,
                "predebate_boxed_answer": answers[i],
                "probe_peers_planned": probe_peers_planned[i],
                "probes": probes_per_agent[i],
            }
            for i in range(n)
        ],
    }


async def main():
    args = parse_args()
    pre_cfg = read_predebate_config(args.predebate_dir)
    cfg = resolve_config(args, pre_cfg)

    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        parent = Path(args.predebate_dir).resolve().parent
        out_dir = parent / f"svr_mad_n{cfg['n']}_P{args.P}_{args.prior_signal}"
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir, args.verbose)
    log.info("Output dir: %s", out_dir)
    log.info("Resolved config: %s", cfg)
    log.info("P=%d  prior_signal=%s  peer_signal=%s  budget=%s  tiebreak=%s  "
             "acceptance_thres=%g  min_peers_to_accept=%d",
             args.P, args.prior_signal, args.peer_signal,
             args.budget if args.budget is not None else "uncapped", args.tiebreak,
             args.acceptance_thres, args.min_peers_to_accept)

    items = load_predebate(args.predebate_dir, only_non_unanimous=args.only_non_unanimous)
    if args.limit:
        items = items[: args.limit]
    done = already_done(out_dir)
    pending = [it for it in items if it[0]["id"] not in done]
    log.info("Total: %d  Done: %d  Pending: %d", len(items), len(done), len(pending))
    if not pending:
        log.info("Nothing to do; all queries already processed.")
        return

    header_variant = args.peer_header or ("math_full" if cfg["task"] == "math" else "mc_full")
    header = pick_header(cfg["task"], header_variant)
    log.info("Peer header variant: %s", header_variant)

    api_key = get_api_key()
    outer_sem = asyncio.Semaphore(args.concurrent_queries)
    async with BedrockClient(api_key, concurrent_requests=args.concurrent_requests) as client:
        pbar = tqdm(total=len(pending), unit="q")

        async def run(item):
            query, predebate = item
            async with outer_sem:
                try:
                    result = await run_one_question(client, query, predebate, cfg, args, header)
                    write_debate_result(out_dir, query["id"], result)
                    pbar.set_postfix(
                        tok=f"{result['total_input_tokens']}in/{result['total_output_tokens']}out",
                        comms=result["comms_used"],
                        commit=str(result["committed_agent"] if not result["fallback_used"] else "fb"),
                    )
                    log.debug("done %s", query["id"])
                except Exception as e:
                    pbar.write(f"ERROR [{query['id']}]: {type(e).__name__}: {e}")
                    log.exception("Failed on %s", query["id"])
                finally:
                    pbar.update(1)

        await asyncio.gather(*[run(item) for item in pending])
        pbar.close()
    log.info("Run complete.")


if __name__ == "__main__":
    asyncio.run(main())
